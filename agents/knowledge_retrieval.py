"""
agents/knowledge_retrieval.py — Knowledge Retrieval Orchestrator.

Architecture contract:
  Coordinator is the ONLY component that calls this module.
  Agent nodes MUST NOT import or call any function here directly.

Single-pass design:
  1. build_retrieval_plan(category, entities) → RetrievalPlan dict
     Maps email category + entities to a structured query schedule.

  2. execute_retrieval_plan(plan, raw_email, entities, inv_id) → (KnowledgePackage, traces)
     Runs ALL KB queries in one structured pass. Returns:
       - KnowledgePackage (shared by all agents via coordinator_context)
       - RetrievalTrace list (audit log — one entry per KB query)
     Result is cached by investigation_id so retried agents reuse it.

Resolvers (no LLM, pure text analysis on KB chunks):
  Module Resolver       — extract *Service / *Controller / CamelCase names
  Architecture Resolver — dedicated queries for architecture/README docs
  Repository Summary    — categorize module names by suffix pattern
  Previous Investigation Memory — search KB for similar past reports

Validation:
  kb_blocks_question(question, package) → bool
  Coordinator calls this to suppress Human_Review questions about things
  that are already documented in the KnowledgePackage.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

logger = logging.getLogger("knowledge_retrieval")


# =============================================================================
# CONSTANTS
# =============================================================================

# Phase 6/10: derive investigation collections from registry (no hard-coding).
from kb_collection_registry import investigation_collection_names as _inv_col_names

_COLLECTIONS = tuple(_inv_col_names())

# Per-category: which investigation collections to prioritise (order matters).
# prompt_collection is intentionally absent — it is NOT an investigation target.
_CATEGORY_COLLECTIONS: dict[str, list[str]] = {
    "bug_report":            ["technical_collection", "source_code_collection", "business_collection"],
    "feature_request":       ["business_collection",  "technical_collection",   "source_code_collection"],
    "support_request":       ["business_collection",  "technical_collection"],
    "architecture_review":   ["technical_collection", "business_collection",    "source_code_collection"],
    "investigation_request": ["technical_collection", "source_code_collection", "business_collection"],
    "general_question":      ["business_collection",  "technical_collection"],
}

# Runtime assertion: every listed collection must be a registered investigation target.
def _assert_category_collections() -> None:
    inv = set(_inv_col_names())
    for cat, cols in _CATEGORY_COLLECTIONS.items():
        for col in cols:
            if col not in inv:
                raise ValueError(
                    f"_CATEGORY_COLLECTIONS[{cat!r}] lists '{col}' which is NOT "
                    f"an investigation target in kb_collection_registry. "
                    f"Remove it or set is_investigation_target=True in the registry."
                )

_assert_category_collections()

# Suffix patterns recognised by Module Resolver and Repository Summary
_MODULE_SUFFIXES = (
    "Service", "Module", "Handler", "Manager", "Controller",
    "Repository", "Processor", "Adapter", "Gateway", "Provider",
    "Factory", "Builder", "Client", "Helper", "Validator",
)

# Architecture-focused queries (run on business + technical collections)
_ARCH_QUERIES = [
    "kiến trúc hệ thống tổng quan modules services components",
    "architecture overview system design diagram",
]


# =============================================================================
# PROCESS-LEVEL CACHE  (investigation_id → KnowledgePackage)
# =============================================================================

_PACKAGE_CACHE: dict[str, dict[str, Any]] = {}


def get_cached_package(inv_id: str) -> dict[str, Any] | None:
    return _PACKAGE_CACHE.get(inv_id)


def cache_package(inv_id: str, package: dict[str, Any]) -> None:
    _PACKAGE_CACHE[inv_id] = package
    if len(_PACKAGE_CACHE) > 50:
        oldest_key = next(iter(_PACKAGE_CACHE))
        del _PACKAGE_CACHE[oldest_key]


def invalidate_cache(inv_id: str) -> None:
    _PACKAGE_CACHE.pop(inv_id, None)


# =============================================================================
# LOW-LEVEL KB ACCESS  (coordinator-only — agents must not import this)
# =============================================================================

def _kb_search_raw(query: str, collection: str, n: int) -> tuple[list[dict], float]:
    """Query one KB collection via AIGateway. Returns (results, elapsed_ms)."""
    t0 = time.perf_counter()
    try:
        from core.ai_gateway import get_ai_gateway
        results    = get_ai_gateway().retrieve(query, collection, top_k=n)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return results, round(elapsed_ms, 1)
    except Exception as exc:
        logger.warning("KB search error (%s): %s", collection, exc)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return [], round(elapsed_ms, 1)


# =============================================================================
# MODULE RESOLVER  (no LLM — regex on KB chunk text + metadata)
# =============================================================================

def _extract_module_names(chunks: list[dict]) -> list[str]:
    """Extract component/service/module names from KB chunks."""
    found: set[str] = set()
    suffix_re = "|".join(_MODULE_SUFFIXES)
    camel_suffix_pat = re.compile(r'\b[A-Z][a-zA-Z0-9]+(?:' + suffix_re + r')\b')
    camel_bare_pat   = re.compile(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b')
    snake_mod_pat    = re.compile(
        r'\b[a-z][a-z0-9_]+(?:_service|_module|_handler|_manager|'
        r'_controller|_repository|_processor)\b'
    )
    _FALSE_POSITIVES = {
        "True", "False", "None", "List", "Dict", "Type", "Optional",
        "Callable", "Union", "Tuple", "String", "Integer", "Boolean",
    }

    for chunk in chunks:
        text = chunk.get("content", chunk.get("page_content", ""))
        meta = chunk.get("metadata", {}) or {}

        # Metadata source_file is reliable — extract stem
        src = meta.get("source_file", "") or meta.get("source", "") or ""
        if src:
            stem = re.sub(r'\.[^.]+$', '', src.split("/")[-1].split("\\")[-1])
            if stem and len(stem) >= 3:
                found.add(stem)

        for m in camel_suffix_pat.finditer(text):
            found.add(m.group())
        for m in camel_bare_pat.finditer(text):
            word = m.group()
            if len(word) >= 4 and word not in _FALSE_POSITIVES:
                found.add(word)
        for m in snake_mod_pat.finditer(text):
            found.add(m.group())

    return sorted(found)[:40]


def _extract_api_paths(chunks: list[dict]) -> list[str]:
    """Extract REST API endpoint patterns from KB chunks."""
    found: set[str] = set()
    api_verb_pat = re.compile(r'(?:GET|POST|PUT|DELETE|PATCH)\s+(/[^\s,\'"<>\{\}|\\^`\[\]]{3,80})')
    api_path_pat = re.compile(r'(?:^|\s)(/api/[^\s,\'"<>\{\}|\\^`\[\]]{3,80})', re.MULTILINE)

    for chunk in chunks:
        text = chunk.get("content", chunk.get("page_content", ""))
        for m in api_verb_pat.finditer(text):
            found.add(m.group(0)[:80])
        for m in api_path_pat.finditer(text):
            found.add(m.group(1)[:80])
    return sorted(found)[:20]


def _build_module_graph(chunks: list[dict]) -> dict[str, list[str]]:
    """
    Lightweight co-occurrence graph: if two module names appear in the same chunk,
    they're likely related.  Returns {module: [related, ...]} — no LLM.
    """
    suffix_re = "|".join(_MODULE_SUFFIXES)
    camel_suffix_pat = re.compile(r'\b[A-Z][a-zA-Z0-9]+(?:' + suffix_re + r')\b')
    graph: dict[str, set[str]] = {}

    for chunk in chunks:
        text  = chunk.get("content", chunk.get("page_content", ""))
        names = list({m.group() for m in camel_suffix_pat.finditer(text)})
        for i, name in enumerate(names):
            graph.setdefault(name, set())
            for j, other in enumerate(names):
                if i != j:
                    graph[name].add(other)

    return {k: sorted(v)[:8] for k, v in graph.items() if v}


# =============================================================================
# REPOSITORY SUMMARY BUILDER
# =============================================================================

def _build_repository_summary(module_names: list[str]) -> dict[str, list[str]]:
    """Categorize found module names by suffix pattern."""
    summary: dict[str, list[str]] = {
        "modules": [], "services": [], "controllers": [],
        "repositories": [], "databases": [], "queues": [], "apis": [],
    }
    for name in module_names:
        lw = name.lower()
        if any(lw.endswith(s) for s in ("service", "provider", "gateway", "client")):
            summary["services"].append(name)
        elif any(lw.endswith(s) for s in ("controller", "handler", "router")):
            summary["controllers"].append(name)
        elif any(lw.endswith(s) for s in ("repository", "dao", "store")):
            summary["repositories"].append(name)
        elif any(lw.endswith(s) for s in ("db", "database", "schema", "migration")):
            summary["databases"].append(name)
        elif any(lw.endswith(s) for s in ("queue", "consumer", "producer", "broker")):
            summary["queues"].append(name)
        else:
            summary["modules"].append(name)
    return summary


# =============================================================================
# ARCHITECTURE RESOLVER
# =============================================================================

def _fmt_chunks(chunks: list[dict], max_chars: int = 3000, prefix: str = "") -> str:
    """Format KB chunks into a context string."""
    parts: list[str] = []
    total = 0
    for i, r in enumerate(chunks):
        text = r.get("content", r.get("page_content", ""))[:600]
        if total + len(text) > max_chars:
            break
        parts.append(f"[{prefix}{i+1}] {text}")
        total += len(text)
    return "\n\n".join(parts) if parts else "(Không tìm thấy ngữ cảnh)"


def _resolve_architecture_context(arch_chunks: list[dict]) -> str:
    if not arch_chunks:
        return "(Không tìm thấy tài liệu kiến trúc)"
    return _fmt_chunks(arch_chunks, max_chars=2500, prefix="arch-")


# =============================================================================
# PREVIOUS INVESTIGATION MEMORY
# =============================================================================

def _search_prev_investigations(
    category:     str,
    email_snippet: str,
) -> list[dict[str, Any]]:
    """Search KB for past investigation reports similar to the current email."""
    query = f"{category} {email_snippet[:200]}"
    results: list[dict[str, Any]] = []

    for col in _inv_col_names()[:2]:   # top-2 investigation collections (business + technical)
        chunks, _ = _kb_search_raw(query, col, n=4)
        for r in chunks:
            text = r.get("content", r.get("page_content", ""))
            if any(
                kw in text.lower()
                for kw in ("root cause", "nguyên nhân", "investigation", "điều tra", "incident")
            ):
                meta = r.get("metadata", {}) or {}
                results.append({
                    "source":  meta.get("source_file", col),
                    "excerpt": text[:300],
                    "score":   round(float(r.get("score", 0.0)), 3),
                })
        if len(results) >= 3:
            break

    return results[:3]


# =============================================================================
# RETRIEVAL PLAN BUILDER
# =============================================================================

def build_retrieval_plan(
    category:     str,
    entities:     list[str],
    scope_status: str = "IN_SCOPE",
) -> dict[str, Any]:
    """
    Create a RetrievalPlan based on email category and extracted entities.
    The plan is executed ONCE per investigation by execute_retrieval_plan().

    Returns a plain dict (RetrievalPlan schema):
      category, queries, ordered_collections, enable_* flags
    """
    ordered_cols = _CATEGORY_COLLECTIONS.get(
        category,
        ["business_collection", "technical_collection", "source_code_collection"],
    )

    queries: list[dict[str, Any]] = []

    # Primary query: email-level (placeholder resolved at execution time)
    for col in ordered_cols:
        top_k = 5 if col in ("business_collection", "technical_collection") else 4
        queries.append({
            "collection": col, "query": "__email__",
            "top_k": top_k, "priority": "primary",
        })

    # Entity-level queries (up to 4 entities per collection)
    for i, _ in enumerate(entities[:4]):
        for col in ordered_cols:
            queries.append({
                "collection": col, "query": f"__entity_{i}__",
                "top_k": 3, "priority": "secondary",
            })

    # Architecture queries always run on technical + business
    for aq in _ARCH_QUERIES:
        queries.append({"collection": "technical_collection", "query": aq, "top_k": 3, "priority": "arch"})
        queries.append({"collection": "business_collection",  "query": aq, "top_k": 2, "priority": "arch"})

    return {
        "category":                         category,
        "queries":                          queries,
        "ordered_collections":              ordered_cols,
        "enable_module_resolver":           True,
        "enable_architecture_resolver":     True,
        "enable_repository_summary":        True,
        "enable_prev_investigation_memory": (scope_status != "OUT_OF_SCOPE"),
    }


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

def execute_retrieval_plan(
    plan:             dict[str, Any],
    raw_email:        str,
    entities:         list[str],
    investigation_id: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Execute a RetrievalPlan in a single structured pass.

    All KB queries run here — never in agent nodes.

    Returns:
        (KnowledgePackage, [RetrievalTrace])

    KnowledgePackage keys:
        email, category,
        business_context, technical_context, source_code_context, architecture_context,
        known_modules, known_apis, module_graph, repository_summary,
        related_investigations,
        known_objects (set by coordinator after entity boundary check),
        unknown_objects (set by coordinator),
        scope_status (set by coordinator),
        _retrieval_trace (internal, not for agents)
    """
    if investigation_id and investigation_id in _PACKAGE_CACHE:
        logger.debug("KnowledgePackage cache hit: %s", investigation_id)
        cached = _PACKAGE_CACHE[investigation_id]
        return cached, cached.get("_retrieval_trace", [])

    category = plan.get("category", "")
    queries  = plan.get("queries", [])

    def _resolve_q(template: str) -> str:
        if template == "__email__":
            return raw_email[:300]
        for i, ent in enumerate(entities):
            if template == f"__entity_{i}__":
                return ent
        return template

    # ── Execute all queries, bucket by collection ──────────────────────────────
    biz_chunks:  list[dict] = []
    tech_chunks: list[dict] = []
    code_chunks: list[dict] = []
    arch_chunks: list[dict] = []
    traces:      list[dict[str, Any]] = []

    # Per-collection deduplication sets
    seen: dict[str, set[str]] = {col: set() for col in _COLLECTIONS}

    for q_spec in queries:
        col      = q_spec.get("collection", "business_collection")
        q_text   = _resolve_q(q_spec.get("query", ""))
        top_k    = q_spec.get("top_k", 4)
        priority = q_spec.get("priority", "secondary")

        if not q_text.strip():
            continue

        results, elapsed_ms = _kb_search_raw(q_text, col, top_k)

        scores = [
            float(r.get("score", 0.0))
            for r in results
            if isinstance(r.get("score"), (int, float))
        ]
        traces.append({
            "collection":    col,
            "query":         q_text[:120],
            "top_k":         top_k,
            "priority":      priority,
            "results_count": len(results),
            "avg_score":     round(sum(scores) / len(scores), 3) if scores else 0.0,
            "missing":       len(results) == 0,
            "elapsed_ms":    elapsed_ms,
        })

        col_seen = seen.get(col, set())
        for r in results:
            content = r.get("content", r.get("page_content", ""))
            key = content[:80]
            if key in col_seen:
                continue
            col_seen.add(key)
            seen[col] = col_seen

            if priority == "arch":
                arch_chunks.append(r)
            elif col == "business_collection":
                biz_chunks.append(r)
            elif col == "technical_collection":
                tech_chunks.append(r)
            elif col == "source_code_collection":
                code_chunks.append(r)

    # ── Format context strings ─────────────────────────────────────────────────
    biz_ctx  = _fmt_chunks(biz_chunks,  max_chars=3000, prefix="")
    tech_ctx = _fmt_chunks(tech_chunks, max_chars=3000, prefix="")
    code_ctx = _fmt_chunks(code_chunks, max_chars=2500, prefix="")

    # ── Module Resolver ────────────────────────────────────────────────────────
    all_chunks   = biz_chunks + tech_chunks + code_chunks
    known_modules: list[str] = []
    known_apis:    list[str] = []
    module_graph:  dict[str, list[str]] = {}

    if plan.get("enable_module_resolver"):
        known_modules = _extract_module_names(all_chunks)
        known_apis    = _extract_api_paths(all_chunks)
        module_graph  = _build_module_graph(all_chunks)

    # ── Architecture Resolver ──────────────────────────────────────────────────
    arch_ctx = "(skipped)"
    if plan.get("enable_architecture_resolver"):
        arch_ctx = _resolve_architecture_context(arch_chunks)

    # ── Repository Summary ─────────────────────────────────────────────────────
    repo_summary: dict[str, list[str]] = {
        "modules": [], "services": [], "controllers": [],
        "repositories": [], "databases": [], "queues": [], "apis": [],
    }
    if plan.get("enable_repository_summary"):
        repo_summary = _build_repository_summary(known_modules)

    # ── Previous Investigation Memory ──────────────────────────────────────────
    prev_invs: list[dict[str, Any]] = []
    if plan.get("enable_prev_investigation_memory"):
        prev_invs = _search_prev_investigations(category, raw_email)

    # ── Assemble KnowledgePackage ──────────────────────────────────────────────
    package: dict[str, Any] = {
        # Input context (readable by agents through coordinator_context)
        "email":                  raw_email,
        "category":               category,
        # Context strings — formatted for LLM prompts
        "business_context":       biz_ctx,
        "technical_context":      tech_ctx,
        "source_code_context":    code_ctx,
        "architecture_context":   arch_ctx,
        # Resolved structure (Module Resolver output)
        "known_modules":          known_modules,
        "known_apis":             known_apis,
        "module_graph":           module_graph,
        # Repository summary
        "repository_summary":     repo_summary,
        # Previous investigation memory
        "related_investigations": prev_invs,
        # KB boundary — populated by coordinator after entity boundary check
        "known_objects":          [],
        "unknown_objects":        [],
        "scope_status":           "UNKNOWN",
        # Internal audit — not exposed to agents directly
        "_retrieval_trace":       traces,
    }

    if investigation_id:
        cache_package(investigation_id, package)

    return package, traces


# =============================================================================
# HUMAN QUESTION VALIDATOR
# =============================================================================

def kb_blocks_question(question: str, package: dict[str, Any]) -> bool:
    """
    Returns True when the question is about something ALREADY documented in the
    KnowledgePackage.  Coordinator uses this to suppress redundant Human_Review
    questions (requirement: "if module known, Human_Review must not ask about it").

    A question is blocked when EVERY module-like name it mentions can be found
    in the package's known_modules, known_apis, or known_objects list.

    Conservative — only blocks when ALL named entities are confirmed known.
    """
    if not question:
        return False

    known: set[str] = set()
    for m in package.get("known_modules", []):
        known.add(m.lower())
    for api in package.get("known_apis", []):
        known.add(api.lower())
    for obj in package.get("known_objects", []):
        known.add(obj.lower())

    if not known:
        return False

    suffix_re = "|".join(_MODULE_SUFFIXES)
    modules_in_q = re.findall(
        r'\b[A-Za-z][a-zA-Z0-9]+(?:' + suffix_re + r')\b',
        question,
    )
    if not modules_in_q:
        return False

    return all(m.lower() in known for m in modules_in_q)
