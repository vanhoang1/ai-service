"""
kb_generator.py — Documentation-First Knowledge Base Generator.

On first startup (knowledge/ empty):
  1. Scan SOURCE_CODE_ROOT for source files (.py, .js, .ts, .sql)
  2. Classify each file (service/model/route/workflow/repository/other)
  3. Generate structured Markdown via LLM for each file
  4. Static-analyse LangGraph graphs to generate workflow docs
  5. Generate cross-file architecture doc from all module summaries
  6. Write all docs to knowledge/{type}/ on disk
  7. Chunk semantically (by Markdown heading) with rich metadata
  8. Embed into business_collection / technical_collection

Subsequent startups (knowledge/ already populated):
  1. Compute SHA-256 hash for every source file
  2. Compare against fingerprint SQLite store
  3. Regenerate only docs for changed/new files
  4. Re-embed only the affected documents
  5. Update fingerprint store

ENV:
  DOCUMENT_ROOT              ./knowledge
  SOURCE_CODE_ROOT           path to POS source code (defaults to WORK_DIR)
  AUTO_GENERATE_DOCUMENTS    true
  AUTO_GENERATE_WORKFLOWS    true
  AUTO_GENERATE_ARCHITECTURE true
  AUTO_GENERATE_API_CATALOG  true
  AUTO_GENERATE_DATABASE_DOCS true
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import APIRouter

load_dotenv(Path(__file__).parent / ".env")

logger = logging.getLogger("kb_generator")

# =============================================================================
# CONFIGURATION
# =============================================================================

_ROOT = Path(__file__).parent

DOCUMENT_ROOT     = Path(os.getenv("DOCUMENT_ROOT", str(_ROOT / "knowledge"))).resolve()
SOURCE_CODE_ROOT  = Path(os.getenv(
    "SOURCE_CODE_ROOT",
    os.getenv("WORK_DIR", str(_ROOT / "work"))
)).resolve()

AUTO_GENERATE      = os.getenv("AUTO_GENERATE_DOCUMENTS",    "true").lower()  == "true"
GEN_WORKFLOWS      = os.getenv("AUTO_GENERATE_WORKFLOWS",    "true").lower()  == "true"
GEN_ARCHITECTURE   = os.getenv("AUTO_GENERATE_ARCHITECTURE", "true").lower()  == "true"
GEN_API_CATALOG    = os.getenv("AUTO_GENERATE_API_CATALOG",  "true").lower()  == "true"
GEN_DATABASE_DOCS  = os.getenv("AUTO_GENERATE_DATABASE_DOCS","true").lower()  == "true"

# ── One-time bootstrap control ────────────────────────────────────────────────
# KB_AUTO_BOOTSTRAP   — allow first-time build on startup (default: true)
# KB_REBUILD_ON_START — force rebuild even if flag exists (default: false)
# KB_WATCH_MODE       — enable continuous file watching (default: false)
# KB_READ_ONLY        — after flag created, KB is read-only (default: true)
KB_AUTO_BOOTSTRAP   = os.getenv("KB_AUTO_BOOTSTRAP",   "true").lower()  == "true"
KB_REBUILD_ON_START = os.getenv("KB_REBUILD_ON_START",  "false").lower() == "true"
KB_WATCH_MODE       = os.getenv("KB_WATCH_MODE",        "false").lower() == "true"
KB_READ_ONLY        = os.getenv("KB_READ_ONLY",         "true").lower()  == "true"

FINGERPRINT_DB      = DOCUMENT_ROOT / "cache" / "fingerprints.db"
KB_INITIALIZED_FLAG = DOCUMENT_ROOT / "cache" / "kb_initialized.flag"

# knowledge/ subdirectory → ChromaDB collection
# Phase 10: derived from kb_collection_registry.SUBDIR_TO_COLLECTION at import time.
# To add a new subdir: add it to ingestion_subdirs in the matching CollectionSpec.
from kb_collection_registry import SUBDIR_TO_COLLECTION as _SUBDIR_COLLECTION

# Source file extensions considered for analysis
_CODE_EXTS  = {".py", ".js", ".ts"}
_SQL_EXTS   = {".sql"}
_SKIP_DIRS  = {"node_modules", "__pycache__", ".git", "dist", "build", "venv", ".venv"}

# Signals for file classification
_ROUTE_SIGNALS   = {"router", "route", "controller", "handler", "view", "endpoint"}
_SERVICE_SIGNALS = {"service", "manager", "processor", "worker"}
_MODEL_SIGNALS   = {"model", "schema", "entity", "dto", "type"}
_REPO_SIGNALS    = {"repository", "repo", "dao", "store"}
_GRAPH_SIGNALS   = {"stategraph", "stategraph", "add_node", "add_edge", "langgraph"}

# Max source chars sent to LLM per file
_MAX_SOURCE_CHARS = 5000
# Max section chars before paragraph-splitting
_MAX_SECTION_CHARS = 800


# =============================================================================
# DATACLASSES
# =============================================================================

@dataclass
class GeneratedChunk:
    """One semantic chunk from a generated Markdown document."""
    content:     str
    collection:  str   # "business_collection" | "technical_collection" | "source_code_collection" | "prompt_collection"
    metadata:    dict  # source_type, document_type, module, source_file, heading, …

@dataclass
class KBGenerationResult:
    files_scanned:    int = 0
    files_changed:    int = 0
    docs_generated:   int = 0
    chunks_embedded:  int = 0
    errors:           list[str] = field(default_factory=list)
    elapsed_s:        float = 0.0
    skipped_reason:   Optional[str] = None


# =============================================================================
# 1. FINGERPRINT STORE
# =============================================================================

class FingerprintStore:
    """
    SHA-256 hash cache for every source file that has been analysed.
    Persisted in knowledge/cache/fingerprints.db so it survives restarts.
    """

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fingerprints (
                    source_path  TEXT PRIMARY KEY,
                    hash         TEXT NOT NULL,
                    doc_path     TEXT,
                    doc_type     TEXT,
                    updated_at   REAL NOT NULL
                )
            """)

    def get_hash(self, source_path: str) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT hash FROM fingerprints WHERE source_path = ?", (source_path,)
            ).fetchone()
        return row["hash"] if row else None

    def save(self, source_path: str, file_hash: str,
             doc_path: Optional[str] = None, doc_type: Optional[str] = None) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO fingerprints
                   (source_path, hash, doc_path, doc_type, updated_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (source_path, file_hash, doc_path, doc_type, time.time()),
            )

    def remove(self, source_path: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM fingerprints WHERE source_path = ?", (source_path,))

    def get_all(self) -> dict[str, str]:
        """Return {source_path: hash} for every tracked file."""
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT source_path, hash FROM fingerprints").fetchall()
        return {r["source_path"]: r["hash"] for r in rows}

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM fingerprints").fetchone()[0]


# =============================================================================
# 2. SOURCE CODE SCANNER
# =============================================================================

_FILE_TYPE = str  # "route" | "service" | "model" | "repository" | "workflow" | "database" | "other"


class SourceCodeScanner:
    """Walks SOURCE_CODE_ROOT, returns classified {file_type: [Path]} groups."""

    @staticmethod
    def file_hash(path: Path) -> str:
        h = hashlib.sha256()
        h.update(path.read_bytes())
        return h.hexdigest()

    @staticmethod
    def classify(path: Path) -> _FILE_TYPE:
        name = path.stem.lower()
        if path.suffix in _SQL_EXTS:
            return "database"
        # Peek at content for LangGraph signals
        try:
            snippet = path.read_text(encoding="utf-8", errors="replace")[:3000].lower()
        except Exception:
            snippet = ""
        if any(s in snippet for s in _GRAPH_SIGNALS):
            return "workflow"
        if any(s in name for s in _ROUTE_SIGNALS):
            return "route"
        if any(s in name for s in _SERVICE_SIGNALS):
            return "service"
        if any(s in name for s in _MODEL_SIGNALS):
            return "model"
        if any(s in name for s in _REPO_SIGNALS):
            return "repository"
        return "other"

    @staticmethod
    def scan(root: Path) -> dict[str, list[Path]]:
        groups: dict[str, list[Path]] = {
            "route": [], "service": [], "model": [], "repository": [],
            "workflow": [], "database": [], "other": [],
        }
        if not root.is_dir():
            logger.warning("SOURCE_CODE_ROOT not found: %s", root)
            return groups

        all_exts = _CODE_EXTS | _SQL_EXTS
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(p in _SKIP_DIRS for p in path.parts):
                continue
            if path.suffix.lower() not in all_exts:
                continue
            ftype = SourceCodeScanner.classify(path)
            groups[ftype].append(path)

        total = sum(len(v) for v in groups.values())
        logger.info(
            "SourceCodeScanner: %d files in %s [route=%d service=%d model=%d "
            "repo=%d workflow=%d db=%d other=%d]",
            total, root,
            len(groups["route"]), len(groups["service"]), len(groups["model"]),
            len(groups["repository"]), len(groups["workflow"]),
            len(groups["database"]), len(groups["other"]),
        )
        return groups


# =============================================================================
# 3. SEMANTIC MARKDOWN CHUNKER
# =============================================================================

class SemanticMarkdownChunker:
    """
    Splits a Markdown document by ## headings.
    Each section (heading + content until next same-level heading) becomes one chunk.
    Sections longer than _MAX_SECTION_CHARS are further split by blank line (paragraph).
    All chunks carry structured metadata for retrieval.
    """

    @staticmethod
    def chunk(content: str, base_metadata: dict) -> list[GeneratedChunk]:
        sections = SemanticMarkdownChunker._split_by_headings(content)
        chunks: list[GeneratedChunk] = []

        for heading, body in sections:
            if not body.strip():
                continue
            # Annotate metadata with current section heading
            meta = {**base_metadata, "heading": heading or "intro"}

            if len(body) <= _MAX_SECTION_CHARS:
                chunks.append(GeneratedChunk(
                    content=f"{heading}\n\n{body}".strip() if heading else body.strip(),
                    collection=base_metadata.get("collection", "technical_collection"),
                    metadata=meta,
                ))
            else:
                # Split long sections by paragraph
                paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
                acc: list[str] = []
                acc_len = 0
                for para in paragraphs:
                    if acc_len + len(para) > _MAX_SECTION_CHARS and acc:
                        text = (f"{heading}\n\n" if heading else "") + "\n\n".join(acc)
                        chunks.append(GeneratedChunk(
                            content=text.strip(),
                            collection=base_metadata.get("collection", "technical_collection"),
                            metadata=meta,
                        ))
                        acc = []
                        acc_len = 0
                    acc.append(para)
                    acc_len += len(para)
                if acc:
                    text = (f"{heading}\n\n" if heading else "") + "\n\n".join(acc)
                    chunks.append(GeneratedChunk(
                        content=text.strip(),
                        collection=base_metadata.get("collection", "technical_collection"),
                        metadata=meta,
                    ))
        return chunks

    @staticmethod
    def _split_by_headings(content: str) -> list[tuple[str, str]]:
        """
        Returns list of (heading_line, body_text) pairs.
        First element may have empty heading for content before first heading.
        """
        lines = content.splitlines()
        sections: list[tuple[str, str]] = []
        current_heading = ""
        current_body: list[str] = []

        for line in lines:
            if re.match(r"^#{1,3} ", line):
                if current_body or current_heading:
                    sections.append((current_heading, "\n".join(current_body)))
                current_heading = line.strip()
                current_body = []
            else:
                current_body.append(line)

        if current_body or current_heading:
            sections.append((current_heading, "\n".join(current_body)))

        return sections


# =============================================================================
# 4. LANGGRAPH STATIC DOCUMENTER  (no LLM)
# =============================================================================

class LangGraphDocumenter:
    """
    Extracts graph topology from Python source via regex, without calling LLM.
    Produces a Markdown workflow document for each StateGraph found.
    """

    # Patterns for graph construction calls
    _ADD_NODE = re.compile(r'\.add_node\(\s*["\'](\w+)["\']')
    _ADD_EDGE = re.compile(r'\.add_edge\(\s*["\'](\w+)["\'],\s*["\'](\w+)["\']')
    _COND_EDGE = re.compile(r'\.add_conditional_edges\(\s*["\'](\w+)["\']')
    _STATE_CLASS = re.compile(r'class\s+(\w+)\s*\(.*TypedDict|StateGraph\((\w+)\)')

    @staticmethod
    def generate(file_path: Path, content: str) -> Optional[str]:
        """Returns Markdown doc string, or None if no StateGraph found."""
        if "StateGraph" not in content and "stategraph" not in content.lower():
            return None

        nodes   = LangGraphDocumenter._ADD_NODE.findall(content)
        edges   = LangGraphDocumenter._ADD_EDGE.findall(content)
        c_edges = LangGraphDocumenter._COND_EDGE.findall(content)

        if not nodes:
            return None

        graph_name = file_path.stem.replace("_", " ").title()
        lines = [
            f"# {graph_name} — LangGraph Workflow",
            "",
            "## Overview",
            "",
            f"Workflow defined in `{file_path.name}`. "
            "Automatically generated from static graph analysis.",
            "",
            "## Nodes",
            "",
        ]
        for node in nodes:
            lines.append(f"- `{node}`")
        lines.append("")

        if edges:
            lines.extend(["## Edges (Direct)", ""])
            for src, dst in edges:
                lines.append(f"- `{src}` → `{dst}`")
            lines.append("")

        if c_edges:
            lines.extend(["## Conditional Edges", ""])
            for src in c_edges:
                lines.append(f"- `{src}` → (conditional routing)")
            lines.append("")

        # Try to infer node sequence from edge list
        lines.extend(["## Execution Flow", ""])
        if edges:
            # Build adjacency for a simple linear trace
            _adj: dict[str, list[str]] = {}
            for src, dst in edges:
                _adj.setdefault(src, []).append(dst)
            # Find start node (no incoming edges)
            _all_dst = {d for _, d in edges}
            _starts = [n for n in nodes if n not in _all_dst]
            if _starts:
                _seq = [_starts[0]]
                _cur = _starts[0]
                _visited = {_cur}
                while _cur in _adj:
                    _nxt = _adj[_cur][0]
                    if _nxt in _visited:
                        break
                    _seq.append(_nxt)
                    _visited.add(_nxt)
                    _cur = _nxt
                lines.append("```")
                lines.append("START")
                for n in _seq:
                    lines.append(f"  → {n}")
                lines.append("END")
                lines.append("```")

        lines.extend(["", "## Source File", "", f"`{file_path}`", ""])
        return "\n".join(lines)


# =============================================================================
# 5. LLM DOCUMENT GENERATOR
# =============================================================================

_MODULE_PROMPT = """\
Analyze the following source code file and generate a structured Markdown document.

File: {file_name}
File type: {file_type}

Source code:
```
{content}
```

Generate a Markdown document with these sections (use ## for section headers):

## Purpose
One paragraph explaining what this module does and why it exists.

## Responsibilities
Bullet list of specific things this module is responsible for.

## Dependencies
Bullet list of services, repositories, or modules this depends on (from imports).

## Main Flows
For each significant function or method: brief description of what triggers it and what it does.

## Related APIs
List any HTTP endpoints defined or called (method + path). Write "None" if not applicable.

## Database Tables
List any database tables or models accessed. Write "None" if not applicable.

## Source File
`{file_name}`

Rules:
- Write in {lang} for explanations; use English only for code identifiers, file names, and table names.
- Be specific. Do not write generic descriptions.
- Keep each section concise but complete.
- Output ONLY the Markdown document. No preamble, no commentary.
"""

_FLOW_PROMPT = """\
Analyze the following source code and identify the key business flows or processes.

File: {file_name}

Source code:
```
{content}
```

Generate a Markdown document documenting each flow:

# {module_name} — Business Flows

For each significant flow, write:

## [Flow Name]

### Trigger
What event or action starts this flow.

### Steps
Numbered list of steps in order.

### Input
What data enters this flow.

### Output
What data or side-effect this flow produces.

### Dependencies
Other services or modules called.

### Error Cases
Known failure scenarios.

Rules:
- Write in {lang} for descriptions; English for identifiers.
- Only document flows that are meaningful to business users or engineers debugging issues.
- Output ONLY the Markdown. No preamble.
"""

_API_PROMPT = """\
Analyze the following route/controller file and generate an API catalog.

File: {file_name}

Source code:
```
{content}
```

Generate a Markdown API catalog:

# {module_name} — API Catalog

For each endpoint defined in this file, write:

## [METHOD] [/path]

### Purpose
One sentence description.

### Request
Brief description of body/params.

### Response
Brief description of returned data.

### Services Called
List of services or functions invoked.

### Database Tables
Tables read or written.

Rules:
- Write in {lang} for descriptions; English for method names, paths, and identifiers.
- If an endpoint is not found, write "No endpoints found in this file."
- Output ONLY the Markdown. No preamble.
"""

_DB_PROMPT = """\
Analyze the following database schema or ORM model file and generate database documentation.

File: {file_name}

Source code:
```
{content}
```

Generate a Markdown database document:

# {module_name} — Database Schema

For each table or model found:

## Table: [table_name]

### Purpose
What this table stores.

### Columns
| Column | Type | Description |
|--------|------|-------------|
| id | ... | ... |

### Relationships
Describe foreign keys or associations.

### Used By
List of services or modules that read/write this table.

Rules:
- Write in {lang} for descriptions; English for column names, table names.
- Output ONLY the Markdown. No preamble.
"""

_ARCHITECTURE_PROMPT = """\
You are a senior software architect. Below are summaries of all modules in a system.

{summaries}

Generate a concise system architecture document:

# System Architecture

## Overview
2-3 sentences describing the overall system purpose and design style.

## Core Modules
For each significant module group (routes/services/models):
Brief paragraph describing its role in the system.

## Module Relationships
Describe how modules depend on each other. Include a simple dependency list:
- ModuleA depends on: ModuleB, ModuleC
- ...

## Data Flow
Describe the main data flow from request entry to storage/response.

## Integration Points
External systems, APIs, or databases the system integrates with.

Rules:
- Write in {lang}.
- Be specific to the modules listed. Do not invent relationships not shown in the summaries.
- Output ONLY the Markdown. No preamble.
"""


class LLMDocumentGenerator:
    """Generates Markdown documentation from source code using the expert LLM."""

    def __init__(self, lang: str = "English") -> None:
        self._lang = lang
        self._llm: Optional[object] = None

    def _get_llm(self):
        if self._llm is None:
            from llm_router import LLMRouter
            self._llm = LLMRouter.get("expert")
        return self._llm

    def _call_llm(self, prompt: str) -> str:
        llm = self._get_llm()
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", str(response))
            return content.strip()
        except Exception as exc:
            logger.error("LLMDocumentGenerator LLM call failed: %s", exc)
            return ""

    @staticmethod
    def _truncate(content: str) -> str:
        if len(content) > _MAX_SOURCE_CHARS:
            return content[:_MAX_SOURCE_CHARS] + "\n... [truncated]"
        return content

    def generate_module_doc(self, file_path: Path, content: str) -> str:
        file_type = SourceCodeScanner.classify(file_path)
        prompt = _MODULE_PROMPT.format(
            file_name=file_path.name,
            file_type=file_type,
            content=self._truncate(content),
            lang=self._lang,
        )
        return self._call_llm(prompt)

    def generate_flow_doc(self, file_path: Path, content: str) -> str:
        module_name = file_path.stem.replace("_", " ").title()
        prompt = _FLOW_PROMPT.format(
            file_name=file_path.name,
            module_name=module_name,
            content=self._truncate(content),
            lang=self._lang,
        )
        return self._call_llm(prompt)

    def generate_api_doc(self, file_path: Path, content: str) -> str:
        module_name = file_path.stem.replace("_", " ").title()
        prompt = _API_PROMPT.format(
            file_name=file_path.name,
            module_name=module_name,
            content=self._truncate(content),
            lang=self._lang,
        )
        return self._call_llm(prompt)

    def generate_db_doc(self, file_path: Path, content: str) -> str:
        module_name = file_path.stem.replace("_", " ").title()
        prompt = _DB_PROMPT.format(
            file_name=file_path.name,
            module_name=module_name,
            content=self._truncate(content),
            lang=self._lang,
        )
        return self._call_llm(prompt)

    def generate_architecture_doc(self, module_summaries: dict[str, str]) -> str:
        _entries = []
        for name, summary in list(module_summaries.items())[:40]:  # cap at 40 modules
            _entries.append(f"### {name}\n{summary[:500]}")
        summaries_text = "\n\n".join(_entries) if _entries else "No modules available."
        prompt = _ARCHITECTURE_PROMPT.format(
            summaries=summaries_text,
            lang=self._lang,
        )
        return self._call_llm(prompt)


# =============================================================================
# 6. KB GENERATOR MANAGER
# =============================================================================

@dataclass
class _RunStatus:
    running:       bool = False
    phase:         str  = "idle"
    progress:      int  = 0   # 0-100
    last_result:   Optional[KBGenerationResult] = None
    started_at:    Optional[float] = None


class KBGeneratorManager:
    """
    Top-level orchestrator for Documentation-First KB generation.

    Public API:
        ensure_knowledge_base()   — async-safe: launches background thread if needed
        update_for_file(path)     — called by data_pipeline when source file changes
        get_status()              — current progress
    """

    def __init__(self) -> None:
        self._fingerprints = FingerprintStore(FINGERPRINT_DB)
        self._status       = _RunStatus()
        self._status_lock  = threading.Lock()
        self._kb           = None  # lazy LocalKnowledgeBase singleton

    def _get_kb(self):
        if self._kb is None:
            from kb_registry import get_kb_instance
            self._kb = get_kb_instance()
        return self._kb

    # ── Public: ensure knowledge base exists ──────────────────────────────────

    def ensure_knowledge_base(self) -> None:
        """
        One-time bootstrap on server startup.
        - If kb_initialized.flag exists and KB_REBUILD_ON_START=false → READ ONLY, skip.
        - If flag missing (first run) or KB_REBUILD_ON_START=true → build in background.
        Returns immediately; check get_status() for progress.
        """
        if not KB_AUTO_BOOTSTRAP:
            logger.info("[KB] KB_AUTO_BOOTSTRAP=false, skipping")
            return

        flag_exists = KB_INITIALIZED_FLAG.exists()

        if flag_exists and not KB_REBUILD_ON_START:
            logger.info("[KB] Existing index detected")
            logger.info("[KB] Skip bootstrap")
            logger.info("[KB] Running in READ ONLY mode")
            with self._status_lock:
                self._status.phase    = "read_only"
                self._status.progress = 100
            # Ensure entity catalog exists even in read-only mode
            try:
                from agents.knowledge_boundary import _CATALOG_PATH, build_entity_catalog
                if not _CATALOG_PATH.exists():
                    logger.info("[KB] Entity catalog missing — building in background")
                    threading.Thread(
                        target=build_entity_catalog, daemon=True,
                        name="kb-entity-catalog",
                    ).start()
            except Exception as _cat_exc:
                logger.warning("[KB] Entity catalog startup check failed: %s", _cat_exc)
            return

        if KB_REBUILD_ON_START and flag_exists:
            logger.info("[KB] KB_REBUILD_ON_START=true — deleting existing flag for rebuild")
            KB_INITIALIZED_FLAG.unlink(missing_ok=True)

        with self._status_lock:
            if self._status.running:
                logger.info("[KB] already running, skipping duplicate call")
                return
            self._status.running    = True
            self._status.phase      = "starting"
            self._status.progress   = 0
            self._status.started_at = time.time()

        logger.info("[KB] No existing index found" if not flag_exists else "[KB] Forced rebuild")
        t = threading.Thread(target=self._run, name="kb-generator", daemon=True)
        t.start()

    # ── Public: admin-only force rebuild ──────────────────────────────────────

    def rebuild_knowledge_base(self) -> bool:
        """
        Full forced rebuild: clear all ChromaDB collections, wipe fingerprints,
        delete initialized flag, then re-process every source file.

        Steps (synchronous pre-work, then background _run):
          1. Set running=True so no concurrent rebuild can start.
          2. Clear all ChromaDB collections — log before/after counts.
             Raise RuntimeError if any collection still has vectors after clear.
          3. Delete fingerprints.db so _run() treats ALL files as changed.
          4. Delete kb_initialized.flag.
          5. Start _run() in background thread.

        Returns:
            True  — rebuild started successfully.
            False — another rebuild is already in progress (caller should return 409).
        Raises:
            RuntimeError — collection clear failed (caller should return 500 + not continue).
        """
        # ── Step 1: Atomic running-flag check ──────────────────────────────────
        with self._status_lock:
            if self._status.running:
                logger.warning("[KB] rebuild_knowledge_base called while already running")
                return False
            self._status.running    = True
            self._status.phase      = "clearing collections"
            self._status.progress   = 0
            self._status.started_at = time.time()

        # ── Step 2: Clear ALL ChromaDB collections (synchronous) ───────────────
        try:
            from kb_registry import get_kb_instance
            kb = get_kb_instance()
            for col_name in ("business", "source_code", "technical"):
                try:
                    before = kb._resolve_store(col_name)._collection.count()
                    logger.info("[KB] Collection before delete [%s]: %d vectors", col_name, before)
                    kb.clear_collection(col_name)
                    after = kb._resolve_store(col_name)._collection.count()
                    logger.info("[KB] Collection deleted [%s]", col_name)
                    logger.info("[KB] Collection after delete [%s]: %d vectors", col_name, after)
                    if after != 0:
                        raise RuntimeError(
                            f"[KB] Delete failed: collection '{col_name}' still has {after} vectors"
                        )
                except RuntimeError:
                    raise
                except Exception as exc:
                    raise RuntimeError(
                        f"[KB] Cannot clear collection '{col_name}': {exc}"
                    ) from exc
        except Exception as exc:
            # Reset running flag so the user can retry
            with self._status_lock:
                self._status.running = False
                self._status.phase   = f"error: {exc}"
            logger.error("[KB] Pre-rebuild clear failed — aborting: %s", exc)
            raise

        # ── Step 3: Wipe fingerprints so _run() re-processes ALL files ─────────
        try:
            if FINGERPRINT_DB.exists():
                FINGERPRINT_DB.unlink(missing_ok=True)
                logger.info("[KB] Fingerprint DB cleared — all files will be re-processed")
        except Exception as exc:
            logger.warning("[KB] Could not clear fingerprint DB: %s", exc)

        # ── Step 4: Delete initialization flag ─────────────────────────────────
        if KB_INITIALIZED_FLAG.exists():
            KB_INITIALIZED_FLAG.unlink(missing_ok=True)
            logger.info("[KB] Initialized flag deleted")

        # ── Step 5: Launch background rebuild ──────────────────────────────────
        logger.info("[KB] Rebuild started")
        with self._status_lock:
            self._status.phase    = "starting"
            self._status.progress = 0
        t = threading.Thread(target=self._run, name="kb-generator-rebuild", daemon=True)
        t.start()
        return True

    # ── Public: incremental update for a single changed source file ───────────

    def update_for_file(self, source_path: str) -> bool:
        """
        Regenerate docs for one changed source file and re-embed it.
        No-op when KB_READ_ONLY=true and flag exists (KB is sealed after bootstrap).
        Only active when KB_WATCH_MODE=true or called explicitly by admin.
        """
        if not AUTO_GENERATE:
            return False
        if KB_READ_ONLY and KB_INITIALIZED_FLAG.exists():
            logger.debug("[KB] READ ONLY — skipping update for %s", source_path)
            return False
        path = Path(source_path)
        if path.suffix.lower() not in (_CODE_EXTS | _SQL_EXTS):
            return False
        try:
            new_hash = SourceCodeScanner.file_hash(path)
            old_hash = self._fingerprints.get_hash(source_path)
            if new_hash == old_hash:
                logger.debug("kb_generator: no change in %s", path.name)
                return False
            result = self._process_file(path, SourceCodeScanner.classify(path))
            if result:
                doc_path, chunks = result
                self._embed_chunks(chunks)
                self._fingerprints.save(source_path, new_hash, str(doc_path),
                                        SourceCodeScanner.classify(path))
                logger.info("kb_generator: updated doc for %s → %s (%d chunks)",
                            path.name, doc_path.name, len(chunks))
                return True
        except Exception as exc:
            logger.error("kb_generator: update_for_file failed for %s: %s", source_path, exc)
        return False

    # ── Public: status ────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        flag_exists = KB_INITIALIZED_FLAG.exists()
        flag_info: Optional[dict] = None
        if flag_exists:
            try:
                flag_info = json.loads(KB_INITIALIZED_FLAG.read_text(encoding="utf-8"))
            except Exception:
                flag_info = {"raw": KB_INITIALIZED_FLAG.read_text(encoding="utf-8", errors="replace")}

        with self._status_lock:
            return {
                "running":       self._status.running,
                "phase":         self._status.phase,
                "progress":      self._status.progress,
                "initialized":   flag_exists,
                "read_only":     KB_READ_ONLY and flag_exists,
                "watch_mode":    KB_WATCH_MODE,
                "flag_path":     str(KB_INITIALIZED_FLAG),
                "flag_info":     flag_info,
                "last_result":   vars(self._status.last_result)
                                 if self._status.last_result else None,
                "started_at":    self._status.started_at,
                "fingerprints":  self._fingerprints.count(),
                "document_root": str(DOCUMENT_ROOT),
                "source_root":   str(SOURCE_CODE_ROOT),
            }

    # ── Internal: full generation run ─────────────────────────────────────────

    def _run(self) -> None:
        t0 = time.perf_counter()
        result = KBGenerationResult()
        try:
            self._set_status("scanning", 5)
            scanned = SourceCodeScanner.scan(SOURCE_CODE_ROOT)
            all_files: list[tuple[Path, str]] = [
                (p, ftype) for ftype, paths in scanned.items() for p in paths
            ]
            result.files_scanned = len(all_files)

            if not all_files:
                logger.warning(
                    "kb_generator: no source files found in %s", SOURCE_CODE_ROOT
                )
                result.skipped_reason = f"no source files in {SOURCE_CODE_ROOT}"
                return

            # Determine which files need (re)generation
            self._set_status("fingerprinting", 10)
            existing_hashes = self._fingerprints.get_all()
            changed: list[tuple[Path, str]] = []
            for path, ftype in all_files:
                try:
                    h = SourceCodeScanner.file_hash(path)
                    if existing_hashes.get(str(path)) != h:
                        changed.append((path, ftype))
                except Exception:
                    changed.append((path, ftype))
            result.files_changed = len(changed)

            if not changed:
                logger.info("kb_generator: all %d files up-to-date, nothing to do",
                            len(all_files))
                result.skipped_reason = "all files up-to-date"
                return

            logger.info("kb_generator: %d/%d files need (re)generation",
                        len(changed), len(all_files))

            # Ensure knowledge/ subdirs exist
            self._ensure_dirs()

            # Generate docs for changed files
            self._set_status("generating", 15)
            all_chunks:   list[GeneratedChunk] = []
            module_summaries: dict[str, str]   = {}

            for idx, (path, ftype) in enumerate(changed):
                pct = 15 + int((idx / len(changed)) * 60)
                self._set_status(f"generating ({idx+1}/{len(changed)})", pct)

                try:
                    res = self._process_file(path, ftype)
                    if res is None:
                        continue
                    doc_path, chunks = res
                    all_chunks.extend(chunks)
                    result.docs_generated += 1

                    # Collect a brief module summary for architecture doc
                    _intro = next((c.content for c in chunks
                                   if "## Purpose" in c.content), "")
                    if _intro:
                        module_summaries[path.stem] = _intro[:600]

                    # Save fingerprint
                    file_hash = SourceCodeScanner.file_hash(path)
                    self._fingerprints.save(str(path), file_hash, str(doc_path), ftype)

                except Exception as exc:
                    msg = f"{path.name}: {exc}"
                    result.errors.append(msg)
                    logger.error("kb_generator: error processing %s: %s", path.name, exc)

            # Generate architecture doc (if any module summaries collected)
            if GEN_ARCHITECTURE and module_summaries:
                self._set_status("generating architecture", 78)
                arch_chunks = self._generate_architecture(module_summaries)
                all_chunks.extend(arch_chunks)

            # Embed all chunks
            self._set_status("embedding", 85)
            result.chunks_embedded = self._embed_chunks(all_chunks)

            logger.info(
                "kb_generator: complete — %d docs, %d chunks embedded, %d errors in %.1fs",
                result.docs_generated, result.chunks_embedded,
                len(result.errors), time.perf_counter() - t0,
            )
            logger.info("[KB] Rebuild completed: %d vectors embedded", result.chunks_embedded)

            # Rebuild entity catalog for Knowledge Boundary Validator
            try:
                from agents.knowledge_boundary import build_entity_catalog
                build_entity_catalog()
            except Exception as _cat_exc:
                logger.warning("[KB] Entity catalog build failed (non-fatal): %s", _cat_exc)

            # Build Project Knowledge Catalog (PKC)
            try:
                from catalog.builder import build_catalog
                build_catalog()
                from catalog.store import reload_catalog_store
                reload_catalog_store()
            except Exception as _pkc_exc:
                logger.warning("[Catalog] PKC build failed (non-fatal): %s", _pkc_exc)

            # Write initialization flag — marks KB as sealed for READ ONLY mode
            self._write_flag(result)

        except Exception as exc:
            logger.error("kb_generator: run failed: %s", exc, exc_info=True)
            result.errors.append(f"fatal: {exc}")
        finally:
            result.elapsed_s = round(time.perf_counter() - t0, 2)
            with self._status_lock:
                self._status.running     = False
                self._status.phase       = "read_only" if KB_READ_ONLY else "idle"
                self._status.progress    = 100
                self._status.last_result = result

    # ── Internal: infer rich metadata for prompt_collection chunks ───────────

    @staticmethod
    def _infer_prompt_metadata(path: Path, content: str, nodes: list[str]) -> dict:
        """
        Infer prompt-specific metadata for chunks landing in prompt_collection.

        Returned dict is merged into base_meta before chunking so every chunk
        gets: prompt_type, graph, graph_node, stage, owner, version.
        """
        stem    = path.stem.lower()
        snippet = content[:600].lower()

        # prompt_type
        if "system_message" in snippet or "systemprompt" in snippet:
            prompt_type = "system_prompt"
        elif "planning" in stem or "def plan" in snippet:
            prompt_type = "planning_prompt"
        elif "review" in stem or "evaluator" in stem:
            prompt_type = "review_prompt"
        elif "developer" in stem or "builder" in stem:
            prompt_type = "developer_prompt"
        elif "stategraph" in snippet or "add_node" in snippet:
            prompt_type = "workflow"
        elif "agent" in stem or "analyst" in stem:
            prompt_type = "agent"
        else:
            prompt_type = "workflow"

        # graph
        if any(k in stem for k in ("admin_subgraph", "investigation")):
            graph = "investigation_graph"
        elif "orchestrator" in stem:
            graph = "orchestrator_graph"
        elif "user_subgraph" in stem:
            graph = "user_graph"
        else:
            graph = path.stem

        # graph_node (primary node from static analysis or file stem)
        graph_node = nodes[0] if nodes else path.stem

        # stage
        if "init" in snippet[:200] or "planning" in snippet[:200]:
            stage = "init"
        elif "validate" in snippet[:200]:
            stage = "validate"
        elif "dispatch" in snippet[:200]:
            stage = "dispatch"
        else:
            stage = "analysis"

        return {
            "prompt_type": prompt_type,
            "graph":       graph,
            "graph_node":  graph_node,
            "stage":       stage,
            "owner":       graph_node,
            "version":     "1.0",
        }

    # ── Internal: process one source file → (doc_path, chunks) ───────────────

    def _process_file(self, path: Path, ftype: str) -> Optional[tuple[Path, list[GeneratedChunk]]]:
        """
        Read source file, generate appropriate Markdown, write to disk, return chunks.
        Returns None if file should be skipped.
        """
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            logger.warning("kb_generator: cannot read %s: %s", path, exc)
            return None

        if not content.strip():
            return None

        gen = LLMDocumentGenerator(lang="Vietnamese")
        markdown: Optional[str] = None
        doc_subdir:  str = "technical"
        document_type: str = "module"
        collection:    str = "technical_collection"

        # ── Workflow files: try static analysis first, LLM as fallback ────────
        if ftype == "workflow" and GEN_WORKFLOWS:
            markdown = LangGraphDocumenter.generate(path, content)
            if markdown is None:
                markdown = gen.generate_flow_doc(path, content)
            doc_subdir    = "workflows"
            document_type = "workflow"
            collection    = "prompt_collection"
            # Extract node list for prompt metadata (static analysis only)
            _nodes = list(LangGraphDocumenter._ADD_NODE.findall(content))

        # ── Route / API files ─────────────────────────────────────────────────
        elif ftype == "route" and GEN_API_CATALOG:
            api_doc    = gen.generate_api_doc(path, content)
            module_doc = gen.generate_module_doc(path, content)
            markdown   = (api_doc + "\n\n---\n\n" + module_doc) if api_doc else module_doc
            doc_subdir    = "api"
            document_type = "api"
            collection    = "technical_collection"

        # ── Database / schema files ────────────────────────────────────────────
        elif ftype == "database" and GEN_DATABASE_DOCS:
            markdown      = gen.generate_db_doc(path, content)
            doc_subdir    = "database"
            document_type = "database"
            collection    = "technical_collection"

        elif ftype == "model" and GEN_DATABASE_DOCS:
            db_doc  = gen.generate_db_doc(path, content)
            mod_doc = gen.generate_module_doc(path, content)
            markdown      = (db_doc + "\n\n---\n\n" + mod_doc) if db_doc else mod_doc
            doc_subdir    = "database"
            document_type = "database"
            collection    = "technical_collection"

        # ── Service / repository / other ──────────────────────────────────────
        else:
            module_doc  = gen.generate_module_doc(path, content)
            # Service files also get a flow doc
            if ftype == "service":
                flow_doc = gen.generate_flow_doc(path, content)
                markdown = (module_doc + "\n\n---\n\n" + flow_doc) if flow_doc else module_doc
            else:
                markdown = module_doc
            doc_subdir    = "technical"
            document_type = "module"
            collection    = "technical_collection"

        if not markdown or len(markdown.strip()) < 50:
            logger.warning("kb_generator: LLM returned empty doc for %s", path.name)
            return None

        # Write generated Markdown to disk
        doc_path = DOCUMENT_ROOT / doc_subdir / f"{path.stem}_doc.md"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(markdown, encoding="utf-8")

        # Chunk with rich metadata
        base_meta: dict = {
            "source_type":    "generated_document",
            "document_type":  document_type,
            "module":         path.stem,
            "source_file":    str(path),
            "doc_file":       str(doc_path),
            "collection":     collection,
        }
        # Phase 1: inject prompt-specific metadata for prompt_collection chunks
        if collection == "prompt_collection":
            base_meta.update(
                self._infer_prompt_metadata(path, content, locals().get("_nodes", []))
            )
        chunks = SemanticMarkdownChunker.chunk(markdown, base_meta)

        logger.info(
            "kb_generator: %-40s [%s] → %s (%d chunks)",
            path.name, ftype, doc_path.name, len(chunks)
        )
        return doc_path, chunks

    # ── Internal: architecture doc ────────────────────────────────────────────

    def _generate_architecture(self, module_summaries: dict[str, str]) -> list[GeneratedChunk]:
        gen      = LLMDocumentGenerator(lang="Vietnamese")
        markdown = gen.generate_architecture_doc(module_summaries)
        if not markdown or len(markdown.strip()) < 100:
            return []

        doc_path = DOCUMENT_ROOT / "architecture" / "system_architecture.md"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(markdown, encoding="utf-8")

        base_meta = {
            "source_type":   "generated_document",
            "document_type": "architecture",
            "module":        "system_architecture",
            "source_file":   "generated",
            "doc_file":      str(doc_path),
            "collection":    "technical_collection",
        }
        return SemanticMarkdownChunker.chunk(markdown, base_meta)

    # ── Internal: embed chunks into ChromaDB ──────────────────────────────────

    def _embed_chunks(self, chunks: list[GeneratedChunk]) -> int:
        if not chunks:
            return 0
        try:
            from kb_registry import get_kb_instance
            kb = get_kb_instance()
            return kb.ingest_generated_documents(chunks)
        except Exception as exc:
            logger.error("kb_generator: embed_chunks failed: %s", exc)
            return 0

    # ── Internal: write initialization flag ──────────────────────────────────

    def _write_flag(self, result: KBGenerationResult) -> None:
        """
        Write knowledge/cache/kb_initialized.flag after successful bootstrap.
        Presence of this file signals READ ONLY mode on subsequent startups.
        """
        import datetime as _dt
        try:
            KB_INITIALIZED_FLAG.parent.mkdir(parents=True, exist_ok=True)
            flag_data = {
                "created_at":      _dt.datetime.now().isoformat(),
                "docs_generated":  result.docs_generated,
                "chunks_embedded": result.chunks_embedded,
                "files_scanned":   result.files_scanned,
                "files_changed":   result.files_changed,
                "elapsed_s":       result.elapsed_s,
                "errors":          len(result.errors),
                "source_root":     str(SOURCE_CODE_ROOT),
                "document_root":   str(DOCUMENT_ROOT),
            }
            KB_INITIALIZED_FLAG.write_text(
                json.dumps(flag_data, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
            logger.info("[KB] Bootstrap completed")
            logger.info("[KB] Initialization flag created: %s", KB_INITIALIZED_FLAG)
        except Exception as exc:
            logger.error("[KB] Failed to write initialization flag: %s", exc)

    # ── Internal: status helper ───────────────────────────────────────────────

    def _set_status(self, phase: str, progress: int) -> None:
        with self._status_lock:
            self._status.phase    = phase
            self._status.progress = progress
        logger.info("kb_generator [%d%%] %s", progress, phase)

    # ── Internal: create knowledge/ subdirectory tree ─────────────────────────

    def _ensure_dirs(self) -> None:
        # Phase 10: derive dir list from registry ingestion_subdirs + fixed dirs.
        from kb_collection_registry import SUBDIR_TO_COLLECTION as _smap
        dirs = set(_smap.keys()) | {"architecture", "generated", "cache"}
        for d in sorted(dirs):
            (DOCUMENT_ROOT / d).mkdir(parents=True, exist_ok=True)


# =============================================================================
# SINGLETON
# =============================================================================

_manager_instance: Optional[KBGeneratorManager] = None
_manager_lock     = threading.Lock()


def get_kb_generator() -> KBGeneratorManager:
    global _manager_instance
    if _manager_instance is None:
        with _manager_lock:
            if _manager_instance is None:
                _manager_instance = KBGeneratorManager()
    return _manager_instance


# =============================================================================
# FASTAPI ROUTER
# =============================================================================

kb_generator_router = APIRouter(prefix="/kb-generator", tags=["kb-generator"])


@kb_generator_router.get("/status")
def kb_generator_status():
    """
    Current KB state: initialized flag, read-only mode, phase, progress.
    """
    return get_kb_generator().get_status()


@kb_generator_router.post("/admin/rebuild")
def kb_admin_rebuild():
    """
    Admin endpoint: delete initialization flag and force a full KB rebuild.
    Bypasses KB_READ_ONLY. Use this to re-index after source code changes.
    Returns 409 if a build is already running.
    """
    from fastapi import HTTPException
    started = get_kb_generator().rebuild_knowledge_base()
    if not started:
        raise HTTPException(status_code=409, detail="KB rebuild already running")
    return {"message": "Full KB rebuild triggered", "note": "KB will be READ ONLY again after rebuild completes"}


@kb_generator_router.post("/update-file")
def kb_generator_update_file(source_path: str):
    """
    Regenerate the doc for a single source file.
    No-op if KB is in READ ONLY mode (use /admin/rebuild instead).
    """
    updated = get_kb_generator().update_for_file(source_path)
    return {"updated": updated, "source_path": source_path}
