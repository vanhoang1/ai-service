"""
catalog/extractors/typescript_extractor.py — TypeScript / JavaScript extractor.

Uses regex-based analysis (no TS AST available in stdlib).
Extracts:
  - Express / Fastify route handlers
  - TypeScript class and interface definitions
  - Exported function names
  - NestJS decorators (@Controller, @Injectable, @Module)
  - TypeORM entity / column decorators
  - Prisma model blocks
  - Environment variable reads (process.env.X)
"""
from __future__ import annotations

import re
from pathlib import Path

from catalog.extractors.base import BaseExtractor
from catalog.models import Entity, EntityType

_NAME = "TypeScriptExtractor"

# ── Patterns ───────────────────────────────────────────────────────────────────
_RE_CLASS       = re.compile(r'\bclass\s+(\w+)(?:\s+extends\s+(\w+))?(?:\s+implements\s+([\w,\s]+))?')
_RE_INTERFACE   = re.compile(r'\binterface\s+(\w+)')
_RE_ENUM        = re.compile(r'\benum\s+(\w+)')
_RE_EXPORT_FN   = re.compile(r'\bexport\s+(?:async\s+)?function\s+(\w+)')
_RE_EXPORT_CONST= re.compile(r'\bexport\s+const\s+(\w+)\s*=\s*(?:async\s+)?\(')
_RE_EXPRESS_ROUTE = re.compile(
    r'\b(?:app|router)\.(get|post|put|delete|patch|head)\s*\(\s*["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_RE_NESTJS_CTRL = re.compile(r"@Controller\s*\(\s*['\"]?([^'\")\s]*)['\"]?\s*\)")
_RE_NESTJS_SVC  = re.compile(r"@Injectable\s*\(\s*\)")
_RE_NESTJS_MOD  = re.compile(r"@Module\s*\(")
_RE_TYPEORM_ENT = re.compile(r"@Entity\s*\(\s*(?:['\"]([^'\"]+)['\"])?\s*\)")
_RE_PRISMA_MDL  = re.compile(r'^model\s+(\w+)\s*\{', re.MULTILINE)
_RE_ENV_VAR     = re.compile(r'process\.env\.([A-Z][A-Z0-9_]+)')

# Class-name suffix → EntityType (same convention as Python extractor)
_SUFFIX_MAP: dict[str, EntityType] = {
    "Service":    EntityType.SERVICE,
    "Handler":    EntityType.SERVICE,
    "Manager":    EntityType.SERVICE,
    "Controller": EntityType.CONTROLLER,
    "Router":     EntityType.CONTROLLER,
    "Repository": EntityType.REPOSITORY,
    "Repo":       EntityType.REPOSITORY,
    "Worker":     EntityType.WORKER,
    "Job":        EntityType.JOB,
    "Gateway":    EntityType.INTEGRATION,
    "Client":     EntityType.INTEGRATION,
    "Connector":  EntityType.INTEGRATION,
    "Provider":   EntityType.INTEGRATION,
    "Adapter":    EntityType.INTEGRATION,
    "Module":     EntityType.MODULE,
    "Resolver":   EntityType.CONTROLLER,   # GraphQL
}


class TypeScriptExtractor(BaseExtractor):
    """Extract entities from TypeScript / JavaScript (.ts, .tsx, .js, .jsx) files."""

    SUPPORTED_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs")

    def extract(self, file_path: Path) -> list[Entity]:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        rel    = str(file_path)
        ents:  list[Entity] = []
        lines  = source.splitlines()

        def _line(pos: int) -> int:
            return source[:pos].count("\n") + 1

        # Express routes
        for m in _RE_EXPRESS_ROUTE.finditer(source):
            method = m.group(1).upper()
            path   = m.group(2)
            name   = f"{method} {path}"
            ents.append(Entity.create(
                name=name, type=EntityType.ROUTE,
                source_file=rel, source_line=_line(m.start()),
                description=f"Express route: {method} {path}",
                confidence=0.95, discovered_by=_NAME,
                method=method, path=path,
            ))

        # NestJS @Controller
        for m in _RE_NESTJS_CTRL.finditer(source):
            prefix = m.group(1) or ""
            # Find the class name after this decorator
            rest = source[m.end():]
            cm = _RE_CLASS.search(rest[:200])
            cls_name = cm.group(1) if cm else "UnknownController"
            ents.append(Entity.create(
                name=cls_name, type=EntityType.CONTROLLER,
                source_file=rel, source_line=_line(m.start()),
                description=f"NestJS controller: {cls_name} (prefix: /{prefix})",
                confidence=1.0, discovered_by=_NAME,
                prefix=prefix,
            ))

        # NestJS @Injectable services
        for m in _RE_NESTJS_SVC.finditer(source):
            rest = source[m.end():]
            cm = _RE_CLASS.search(rest[:200])
            if cm:
                ents.append(Entity.create(
                    name=cm.group(1), type=EntityType.SERVICE,
                    source_file=rel, source_line=_line(m.start()),
                    description=f"NestJS injectable service: {cm.group(1)}",
                    confidence=1.0, discovered_by=_NAME,
                ))

        # Classes (generic)
        for m in _RE_CLASS.finditer(source):
            cls_name = m.group(1)
            etype    = _classify_ts_class(cls_name, m.group(2) or "")
            # Skip if we already added from a NestJS decorator
            if not any(e.name == cls_name for e in ents):
                ents.append(Entity.create(
                    name=cls_name, type=etype,
                    source_file=rel, source_line=_line(m.start()),
                    description=f"TypeScript class: {cls_name}",
                    confidence=0.85, discovered_by=_NAME,
                    extends=m.group(2),
                ))

        # Interfaces
        for m in _RE_INTERFACE.finditer(source):
            ents.append(Entity.create(
                name=m.group(1), type=EntityType.ENTITY_MODEL,
                source_file=rel, source_line=_line(m.start()),
                description=f"TypeScript interface: {m.group(1)}",
                confidence=0.9, discovered_by=_NAME,
            ))

        # Enums
        for m in _RE_ENUM.finditer(source):
            ents.append(Entity.create(
                name=m.group(1), type=EntityType.ENUM_CLASS,
                source_file=rel, source_line=_line(m.start()),
                description=f"TypeScript enum: {m.group(1)}",
                confidence=1.0, discovered_by=_NAME,
            ))

        # TypeORM entities
        for m in _RE_TYPEORM_ENT.finditer(source):
            table = m.group(1)
            if table:
                ents.append(Entity.create(
                    name=table, type=EntityType.DATABASE_TABLE,
                    source_file=rel, source_line=_line(m.start()),
                    description=f"TypeORM entity table: {table}",
                    confidence=1.0, discovered_by=_NAME,
                ))

        # Prisma models
        for m in _RE_PRISMA_MDL.finditer(source):
            ents.append(Entity.create(
                name=m.group(1), type=EntityType.DATABASE_TABLE,
                source_file=rel, source_line=_line(m.start()),
                description=f"Prisma model: {m.group(1)}",
                confidence=1.0, discovered_by=_NAME,
                orm="prisma",
            ))

        # Environment variables
        seen_env: set[str] = set()
        for m in _RE_ENV_VAR.finditer(source):
            env = m.group(1)
            if env not in seen_env:
                seen_env.add(env)
                ents.append(Entity.create(
                    name=env, type=EntityType.ENV_VAR,
                    source_file=rel, source_line=_line(m.start()),
                    description=f"Environment variable: {env}",
                    confidence=1.0, discovered_by=_NAME,
                ))

        return ents


def _classify_ts_class(name: str, extends: str) -> EntityType:
    for suffix, etype in _SUFFIX_MAP.items():
        if name.endswith(suffix) and name != suffix:
            return etype
    if "Entity" in extends or "BaseEntity" in extends:
        return EntityType.ENTITY_MODEL
    return EntityType.SERVICE
