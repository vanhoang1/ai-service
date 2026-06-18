"""
catalog/extractors/markdown_extractor.py — Markdown documentation extractor.

Extracts from .md / .mdx files:
  - H1/H2/H3 headings  → system / module / business-feature names
  - HTTP endpoint mentions  → API routes
  - Bold-text product names  → systems / integrations
  - Mermaid diagrams  → workflow relationships (basic parsing)
  - Code blocks  → service / class references
  - Integration / external-system mentions
"""
from __future__ import annotations

import re
from pathlib import Path

from catalog.extractors.base import BaseExtractor
from catalog.models import Entity, EntityType

_NAME = "MarkdownExtractor"

# ── Patterns ───────────────────────────────────────────────────────────────────
_RE_H1 = re.compile(r'^#\s+(.+?)(?:\s+#+)?$',  re.MULTILINE)
_RE_H2 = re.compile(r'^##\s+(.+?)(?:\s+#+)?$', re.MULTILINE)
_RE_H3 = re.compile(r'^###\s+(.+?)(?:\s+#+)?$',re.MULTILINE)

_RE_HTTP_ENDPOINT = re.compile(
    r'\b(GET|POST|PUT|DELETE|PATCH)\s+(/[\w/{}:.-]+)',
)
_RE_INLINE_CODE_SERVICE = re.compile(
    r'`([A-Z][a-zA-Z]+(?:Service|Handler|Manager|Controller|'
    r'Repository|Client|Gateway|Provider|Worker|Job|Cron|Router))`',
)
_RE_BOLD_PRODUCT = re.compile(r'\*\*([A-Z][a-zA-Z0-9\s\-]{2,40})\*\*')
_RE_MERMAID_ARROW = re.compile(r'^\s*(\w[\w\s]+?)\s*--?>.*?(\w[\w\s]+?)\s*$', re.MULTILINE)
_RE_TABLE_COL_NAME = re.compile(r'^\|\s*([a-z_][a-z0-9_]{2,})\s*\|', re.MULTILINE)

# Headings to ignore (too generic to be useful)
_SKIP_HEADINGS: frozenset[str] = frozenset({
    "overview", "introduction", "setup", "installation", "usage",
    "configuration", "examples", "notes", "warning", "important",
    "license", "contributing", "table of contents", "getting started",
    "quick start", "requirements", "dependencies", "environment",
    "deployment", "testing", "debugging", "troubleshooting", "faq",
    "changelog", "roadmap", "todo", "commands", "architecture",
    "design", "implementation", "reference", "api reference",
    "how to", "why", "what", "when", "where", "summary", "description",
    "output", "input", "schema", "request", "response",
    "key constants", "observability", "environment setup",
})


class MarkdownExtractor(BaseExtractor):
    """Extract entities from Markdown / MDX documentation files."""

    SUPPORTED_EXTENSIONS = (".md", ".mdx")

    def extract(self, file_path: Path) -> list[Entity]:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        rel    = str(file_path)
        ents:  list[Entity] = []

        def _line(pos: int) -> int:
            return source[:pos].count("\n") + 1

        # H1 headings → system-level names
        for m in _RE_H1.finditer(source):
            heading = _clean(m.group(1))
            if heading and heading.lower() not in _SKIP_HEADINGS:
                ents.append(Entity.create(
                    name=heading, type=EntityType.SYSTEM,
                    source_file=rel, source_line=_line(m.start()),
                    description=f"System or project name from Markdown H1: {heading}",
                    confidence=0.7, discovered_by=_NAME,
                ))

        # H2 headings → module / business-domain names
        for m in _RE_H2.finditer(source):
            heading = _clean(m.group(1))
            if heading and heading.lower() not in _SKIP_HEADINGS:
                ents.append(Entity.create(
                    name=heading, type=EntityType.MODULE,
                    source_file=rel, source_line=_line(m.start()),
                    description=f"Module or domain from Markdown H2: {heading}",
                    confidence=0.65, discovered_by=_NAME,
                ))

        # H3 headings → business features / sub-modules
        for m in _RE_H3.finditer(source):
            heading = _clean(m.group(1))
            if heading and heading.lower() not in _SKIP_HEADINGS and len(heading) > 4:
                ents.append(Entity.create(
                    name=heading, type=EntityType.BUSINESS_FEATURE,
                    source_file=rel, source_line=_line(m.start()),
                    description=f"Feature from Markdown H3: {heading}",
                    confidence=0.55, discovered_by=_NAME,
                ))

        # HTTP API endpoint mentions
        for m in _RE_HTTP_ENDPOINT.finditer(source):
            method = m.group(1)
            path   = m.group(2)
            name   = f"{method} {path}"
            ents.append(Entity.create(
                name=name, type=EntityType.API_ENDPOINT,
                source_file=rel, source_line=_line(m.start()),
                description=f"API endpoint mentioned in docs: {name}",
                confidence=0.9, discovered_by=_NAME,
                method=method, path=path,
            ))

        # Inline code: service / class names
        for m in _RE_INLINE_CODE_SERVICE.finditer(source):
            svc_name = m.group(1)
            ents.append(Entity.create(
                name=svc_name, type=EntityType.SERVICE,
                source_file=rel, source_line=_line(m.start()),
                description=f"Service / class mentioned in docs: {svc_name}",
                confidence=0.8, discovered_by=_NAME,
            ))

        # Bold product names
        for m in _RE_BOLD_PRODUCT.finditer(source):
            product = _clean(m.group(1))
            if product and product.lower() not in _SKIP_HEADINGS and len(product) > 3:
                ents.append(Entity.create(
                    name=product, type=EntityType.SYSTEM,
                    source_file=rel, source_line=_line(m.start()),
                    description=f"System / product from bold text: {product}",
                    confidence=0.6, discovered_by=_NAME,
                ))

        return ents


def _clean(text: str) -> str:
    """Strip Markdown formatting from a heading string."""
    # Remove backticks, asterisks, trailing punctuation
    text = re.sub(r'[`*_]', "", text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)  # [text](link) → text
    return text.strip().rstrip(".")
