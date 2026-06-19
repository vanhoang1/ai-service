"""
agents/knowledge_boundary.py — Knowledge Boundary Validator node.

Inserted immediately after Email_Classifier and before Business_Analyst to
detect entities referenced in an email that do NOT exist in the current
project knowledge base, preventing hallucinated analysis.

Entity extraction : pure regex + rule-based  (zero LLM calls).
Entity catalog    : auto-built from source code + KB docs during KB rebuild.
                    Stored at knowledge/cache/known_entities.json.
Scope status      : IN_SCOPE | PARTIAL | OUT_OF_SCOPE.

Config (.env):
  BOUNDARY_VALIDATOR_ENABLED   — set "false" to disable (default: true)
  BOUNDARY_MIN_COVERAGE        — coverage % below → OUT_OF_SCOPE (default: 50)
  BOUNDARY_PARTIAL_COVERAGE    — coverage % below → PARTIAL (default: 80)
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from agents.state import SystemState

logger = logging.getLogger("knowledge_boundary")

# ── Paths ──────────────────────────────────────────────────────────────────────
_ROOT         = Path(__file__).parent.parent
_CATALOG_PATH = _ROOT / "knowledge" / "cache" / "known_entities.json"

# ── Runtime config ─────────────────────────────────────────────────────────────
BOUNDARY_ENABLED     = os.getenv("BOUNDARY_VALIDATOR_ENABLED", "true").lower() != "false"
BOUNDARY_MIN_COV     = float(os.getenv("BOUNDARY_MIN_COVERAGE",     "50"))  # % < → OUT_OF_SCOPE
BOUNDARY_PARTIAL_COV = float(os.getenv("BOUNDARY_PARTIAL_COVERAGE", "80"))  # % < → PARTIAL

# ── Known external enterprise systems — always matched against catalog ─────────
_ENTERPRISE_SIGNALS: frozenset[str] = frozenset({
    "sap", "salesforce", "oracle", "dynamics", "netsuite", "hubspot",
    "zendesk", "freshdesk", "freshservice", "servicenow", "confluence",
    "sharepoint", "onedrive", "quickbooks", "sage", "epicor", "infor",
    "odoo", "shopify", "magento", "woocommerce", "prestashop", "bigcommerce",
    "stripe", "paypal", "braintree", "adyen", "square", "klarna", "razorpay",
    "twilio", "sendgrid", "mailchimp", "klaviyo", "intercom", "drift",
    "aws", "azure", "gcp", "heroku", "vercel", "netlify", "cloudflare",
    "tableau", "power bi", "looker", "metabase", "grafana", "kibana",
    "datadog", "newrelic", "splunk", "pagerduty",
    "jira", "linear", "asana", "trello", "monday", "basecamp",
    "snowflake", "databricks", "dbt", "airflow", "kafka", "rabbitmq",
    "elasticsearch", "solr", "algolia", "meilisearch",
    "workday", "bamboohr", "adp", "gusto",
    "slack", "teams", "zoom", "google workspace", "office 365", "gsuite",
    "sentry", "bugsnag", "rollbar",
    "twilio", "vonage", "nexmo",
    "wms", "tms", "oms", "pms",                     # generic warehouse/transport/order mgmt
    "erp system", "crm system", "scm system",        # generic enterprise suites
    "pos system",                                    # generic POS (not our specific POS)
})

# ── ALL-CAPS acronyms that are NOT system names ────────────────────────────────
_ACRONYM_NOISE: frozenset[str] = frozenset({
    "API", "URL", "HTTP", "HTTPS", "SQL", "HTML", "CSS", "JSON", "XML",
    "PDF", "CSV", "UTC", "GMT", "SSE", "REST", "CRUD", "JWT", "SSL",
    "TLS", "DNS", "TCP", "UDP", "SSH", "FTP", "SMTP", "IMAP", "POP",
    "RCA", "QA", "UI", "UX", "MVP", "KPI", "SLA", "SLO", "OTP",
    "ID", "DB", "KB", "OK", "LLM", "AI", "RAG", "NLP", "ML", "NER",
    "ETL", "CDN", "CI", "CD", "SSO", "MFA", "ORM", "SDK", "IDE", "VPN",
    "TODO", "FIXME", "NOTE", "INFO", "LOG", "DEBUG", "ERROR", "WARNING",
    "GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS",
    "USD", "EUR", "VND", "GBP", "JPY",
    "AM", "PM", "EST", "PST", "IST",
    "GIF", "PNG", "JPG", "SVG", "MP4",
    "MIN", "MAX", "AVG", "SUM", "COUNT",
    "APP", "WEB", "CMS", "CRM", "ERP",    # generic abbreviations (not specific systems)
})

# ── Single-word nouns that appear capitalised but are NOT system names ─────────
_NOISE_WORDS: frozenset[str] = frozenset({
    "user", "order", "product", "customer", "admin", "service", "system",
    "module", "feature", "request", "response", "page", "button", "form",
    "field", "table", "report", "dashboard", "email", "password", "username",
    "account", "role", "permission", "setting", "config", "data", "file",
    "folder", "path", "link", "image", "text", "message", "notification",
    "alert", "version", "release", "update", "fix", "bug", "issue", "error",
    "status", "type", "name", "value", "date", "time", "number", "count",
    "item", "category", "tag", "label", "code", "key", "token", "session",
    "please", "thank", "thanks", "hello", "dear", "regards", "sincerely",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
    "first", "second", "third", "last", "next", "previous", "current",
    "new", "old", "existing", "available", "required", "optional",
    "true", "false", "null", "none", "undefined",
    "manager", "analyst", "developer", "engineer", "team", "department",
    "workflow", "process", "task", "action", "event", "state", "node",
    "graph", "model", "schema", "class", "method", "function", "variable",
    "test", "dev", "production", "staging", "local",
    "backend", "frontend", "database", "server", "client", "browser",
    "mobile", "desktop", "web", "app", "application",
    "error", "exception", "warning", "info", "debug",
    "start", "stop", "run", "execute", "call", "send", "receive",
    "create", "read", "write", "update", "delete", "list", "get", "post",
})


# =============================================================================
# ENTITY CATALOG
# =============================================================================

class EntityCatalog:
    """
    Loads the known-entity catalog from known_entities.json.
    Empty catalog → fail-open (treat all emails as IN_SCOPE).
    """

    def __init__(self) -> None:
        self._groups: dict[str, list[str]] = {}
        self._flat:   set[str]             = set()
        self.load()

    def load(self) -> None:
        # Try PKC CatalogStore first (richer entity set)
        try:
            from catalog.store import get_catalog_store
            store = get_catalog_store()
            store.ensure_loaded()
            if not store.is_empty():
                self._flat   = store.known_names()
                self._groups = {"pkc": sorted(self._flat)}
                logger.info(
                    "[Boundary] Catalog loaded from CatalogStore: %d entities", len(self._flat)
                )
                return
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("[Boundary] CatalogStore unavailable: %s — falling back to JSON", exc)

        # Fallback: load from known_entities.json
        if not _CATALOG_PATH.exists():
            self._groups = {}
            self._flat   = set()
            logger.debug("[Boundary] Catalog not found at %s — empty catalog", _CATALOG_PATH)
            return
        try:
            raw = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
            self._groups = {k: v for k, v in raw.items() if isinstance(v, list)}
            self._flat = {
                _norm(e)
                for grp in self._groups.values()
                for e in grp
                if e and isinstance(e, str)
            }
            total = sum(len(v) for v in self._groups.values())
            logger.info("[Boundary] Catalog loaded: %d entities across %d groups", total, len(self._groups))
        except Exception as exc:
            logger.error("[Boundary] Catalog load error: %s", exc)
            self._groups = {}
            self._flat   = set()

    def reload(self) -> None:
        self.load()

    def is_known(self, entity: str) -> bool:
        n = _norm(entity)
        if not n or len(n) < 2:
            return False
        if n in self._flat:
            return True
        # Substring match: catalog entry contained in entity or vice versa
        for known in self._flat:
            if len(known) >= 3 and known in n:
                return True
            if len(n) >= 3 and n in known:
                return True
        return False

    def is_empty(self) -> bool:
        return len(self._flat) == 0

    def known_count(self) -> int:
        return len(self._flat)


# ── Singleton ─────────────────────────────────────────────────────────────────
_catalog = EntityCatalog()


def get_catalog() -> EntityCatalog:
    return _catalog


def reload_catalog() -> None:
    _catalog.reload()


# =============================================================================
# ENTITY EXTRACTOR  (pure regex + rule-based, zero LLM)
# =============================================================================

def extract_entities(text: str) -> dict[str, list[str]]:
    """
    Extract named entities from email text without any LLM call.

    Extraction targets:
      - Enterprise system signals (explicit keyword list)
      - ALL-CAPS acronyms that look like system names
      - Multi-word capitalized proper noun phrases
      - CamelCase service / class names
      - Database / datastore names
      - REST API endpoint paths
    """
    systems:   list[str] = []
    services:  list[str] = []
    databases: list[str] = []
    apis:      list[str] = []

    text_lower = text.lower()

    # 1. Enterprise system keyword scan
    for sig in sorted(_ENTERPRISE_SIGNALS):
        if re.search(r'\b' + re.escape(sig) + r'\b', text_lower):
            display = " ".join(w.capitalize() for w in sig.split())
            systems.append(display)

    # 2. ALL-CAPS acronyms (3+ chars) — system names like "POS", "ERP"
    for m in re.finditer(r'\b([A-Z]{3,})\b', text):
        acronym = m.group(1)
        if acronym not in _ACRONYM_NOISE:
            systems.append(acronym)

    # 3. Multi-word capitalized proper noun phrases (2-4 words, e.g. "Gift Shop POS")
    for m in re.finditer(
        r'\b((?:[A-Z][a-z]{2,}(?:\s+|-)){1,3}[A-Z][a-z]{2,})\b',
        text,
    ):
        phrase = m.group(1).strip()
        if not _is_noise_phrase(phrase):
            systems.append(phrase)

    # 4. CamelCase / PascalCase service names
    for m in re.finditer(
        r'\b([A-Z][a-z]+(?:[A-Z][a-z]+)+'
        r'(?:Service|Handler|Manager|Controller|Client|Gateway|'
        r'Connector|Provider|Adapter|Repository|Store|Module|Node|Worker))\b',
        text,
    ):
        services.append(m.group(1))

    # 5. Database / datastore names
    for m in re.finditer(
        r'\b(MySQL|PostgreSQL|MongoDB|Redis|SQLite|Oracle\s*DB|MSSQL|'
        r'SQL\s+Server|ChromaDB|Elasticsearch|Cassandra|DynamoDB|'
        r'MariaDB|CockroachDB|InfluxDB|Neo4j|Pinecone|Weaviate|Qdrant)\b',
        text, re.IGNORECASE,
    ):
        databases.append(m.group(1))

    # 6. REST API endpoint patterns
    for m in re.finditer(r'(?<!\w)/api/v?\d*/[^\s,)"\'<>]+', text):
        apis.append(m.group(0))

    return {
        "systems":   _dedup(systems),
        "services":  _dedup(services),
        "databases": _dedup(databases),
        "apis":      _dedup(apis),
    }


def _is_noise_phrase(phrase: str) -> bool:
    """Return True if this capitalized phrase is a common English expression."""
    words = phrase.lower().split()
    # All words are generic nouns/verbs
    if all(w in _NOISE_WORDS for w in words):
        return True
    # Sentence-starter words
    if words and words[0] in {
        "the", "a", "an", "this", "that", "these", "those",
        "please", "thank", "dear", "when", "what", "how", "where", "which",
    }:
        return True
    return False


def _norm(text: str) -> str:
    return re.sub(r'\s+', ' ', text.lower().strip())


def _dedup(lst: list[str]) -> list[str]:
    seen: set[str] = set()
    out:  list[str] = []
    for item in lst:
        k = _norm(item)
        if k and k not in seen:
            seen.add(k)
            out.append(item)
    return out


def _flatten(extracted: dict[str, list[str]]) -> list[str]:
    return [e for group in extracted.values() for e in group]


# =============================================================================
# BOUNDARY CHECK
# =============================================================================

def check_boundary(text: str) -> dict[str, Any]:
    """
    Run full boundary check on email text.

    Returns a dict with keys:
      extracted        — raw extraction result per group
      all_entities     — flat list of all extracted entities
      known_entities   — entities found in catalog
      unknown_entities — entities NOT found in catalog
      entity_coverage  — float 0.0-100.0
      scope_status     — "IN_SCOPE" | "PARTIAL" | "OUT_OF_SCOPE"
      confidence_cap   — float | None (max allowed confidence for downstream)
      boundary_report  — structured dict for state storage + dashboard
    """
    cat = get_catalog()

    # Catalog empty → fail-open, skip validation
    if cat.is_empty():
        logger.warning("[Boundary] Catalog empty — defaulting to IN_SCOPE")
        return _build_result(
            extracted={}, known=[], unknown=[],
            coverage=100.0, scope="IN_SCOPE", cap=None,
            note="Catalog not yet built — boundary validation skipped. "
                 "Run POST /kb/rebuild to generate catalog.",
        )

    extracted = extract_entities(text)
    all_ents  = _flatten(extracted)

    # No specific entities extracted → generic email, pass through
    if not all_ents:
        return _build_result(
            extracted=extracted, known=[], unknown=[],
            coverage=100.0, scope="IN_SCOPE", cap=None,
            note="No specific system entities detected — assuming in-scope email.",
        )

    known:   list[str] = []
    unknown: list[str] = []
    for ent in all_ents:
        (known if cat.is_known(ent) else unknown).append(ent)

    total    = len(all_ents)
    coverage = round(len(known) / total * 100, 1) if total else 100.0

    if not unknown:
        scope, cap = "IN_SCOPE", None
    elif coverage >= BOUNDARY_PARTIAL_COV:
        scope, cap = "IN_SCOPE", None         # few unknowns, treat as in-scope
    elif coverage >= BOUNDARY_MIN_COV:
        scope, cap = "PARTIAL", coverage      # significant unknowns, cap confidence
    else:
        scope, cap = "OUT_OF_SCOPE", 0.0      # mostly unknown — block workflow

    return _build_result(extracted, known, unknown, coverage, scope, cap)


def _build_result(
    extracted: dict[str, list[str]],
    known: list[str],
    unknown: list[str],
    coverage: float,
    scope: str,
    cap: float | None,
    note: str = "",
) -> dict[str, Any]:
    cat = get_catalog()
    breakdown: dict[str, dict] = {}
    for group, ents in extracted.items():
        if ents:
            breakdown[group] = {
                "found":   [e for e in ents if cat.is_known(e)],
                "missing": [e for e in ents if not cat.is_known(e)],
            }

    report: dict[str, Any] = {
        "scope_status":     scope,
        "coverage":         coverage,
        "known_entities":   known,
        "unknown_entities": unknown,
        "entity_breakdown": breakdown,
        "confidence_cap":   cap,
    }
    if note:
        report["note"] = note

    return {
        "extracted":        extracted,
        "all_entities":     known + unknown,
        "known_entities":   known,
        "unknown_entities": unknown,
        "entity_coverage":  coverage,
        "scope_status":     scope,
        "confidence_cap":   cap,
        "boundary_report":  report,
    }


# =============================================================================
# REPOSITORY MAPPING
# =============================================================================

def _compute_repository_mapping(
    known: list[str],
    unknown: list[str],
) -> tuple[str, float, str]:
    """
    Compute repository_mapping from entity catalog results.

    FOUND     : coverage >= 80% — all or most referenced systems are in project
    PARTIAL   : coverage 50-80% — some systems found, some unrecognized
    NOT_FOUND : coverage < 50%  — referenced systems are mostly not in project

    Used as a technical gate: Technical_Analyst and Root_Cause_Analyzer are
    skipped when NOT_FOUND to prevent hallucinated analysis.
    """
    total = len(known) + len(unknown)
    if total == 0:
        return "FOUND", 1.0, "No specific systems detected — assuming project scope"

    if not unknown:
        return "FOUND", 1.0, f"All {len(known)} detected entities found in project catalog"

    if not known:
        top = ", ".join(unknown[:3])
        return (
            "NOT_FOUND",
            1.0,
            f"0/{total} entities found in project catalog — unrecognized systems: {top}",
        )

    coverage = len(known) / total
    if coverage >= 0.8:
        return "FOUND", coverage, f"{len(known)}/{total} entities matched in project catalog"
    if coverage >= 0.5:
        missing = ", ".join(unknown[:3])
        return "PARTIAL", coverage, f"{len(known)}/{total} entities matched; unrecognized: {missing}"

    missing = ", ".join(unknown[:5])
    return (
        "NOT_FOUND",
        1.0 - coverage,
        f"Only {len(known)}/{total} entities in project catalog; unrecognized systems: {missing}",
    )


# =============================================================================
# LANGGRAPH NODE
# =============================================================================

def knowledge_boundary_validator(state: SystemState) -> dict:
    """
    LangGraph node — Knowledge_Boundary_Validator.
    Runs immediately after Email_Classifier, before Business_Analyst.
    Sets scope_status, entity_coverage, known/unknown_entities, boundary_report.
    """
    if not BOUNDARY_ENABLED:
        return {
            "scope_status":       "IN_SCOPE",
            "entity_coverage":    100.0,
            "known_entities":     [],
            "unknown_entities":   [],
            "boundary_report":    {"note": "Boundary validator disabled"},
            "repository_mapping": "FOUND",
            "system_exists":      True,
            "mapping_confidence": 1.0,
            "boundary_reason":    "Boundary validator disabled — assuming FOUND",
        }

    raw = state.get("raw_email", "") or ""
    t0  = time.perf_counter()

    result  = check_boundary(raw)
    elapsed = round(time.perf_counter() - t0, 4)

    scope    = result["scope_status"]
    coverage = result["entity_coverage"]
    known    = result["known_entities"]
    unknown  = result["unknown_entities"]

    # Repository mapping — technical gate for Technical_Analyst / Root_Cause_Analyzer
    repo_mapping, mapping_conf, boundary_reason = _compute_repository_mapping(known, unknown)
    system_exists = repo_mapping == "FOUND"

    logger.info("[Boundary] Extracted entities: %s",    result["all_entities"])
    logger.info("[Boundary] Known entities:     %s",    known)
    logger.info("[Boundary] Unknown entities:   %s",    unknown)
    logger.info("[Boundary] Coverage=%.1f%%  Scope=%s  RepositoryMapping=%s  elapsed=%.4fs",
                coverage, scope, repo_mapping, elapsed)

    log_entry = (
        f"[Boundary] Coverage={coverage:.0f}%  Scope={scope}  RepositoryMapping={repo_mapping}"
        + (f"  unknown={unknown}" if unknown else "")
    )

    return {
        "scope_status":       scope,
        "entity_coverage":    coverage,
        "known_entities":     known,
        "unknown_entities":   unknown,
        "boundary_report":    result["boundary_report"],
        "repository_mapping": repo_mapping,
        "system_exists":      system_exists,
        "mapping_confidence": round(mapping_conf, 3),
        "boundary_reason":    boundary_reason,
        "investigation_logs": [log_entry],
    }


def _route_after_boundary(state: SystemState) -> str:
    """
    Routing from Knowledge_Boundary_Validator.
      OUT_OF_SCOPE  → Human_Review  (skip all analysis, generate OOS report)
      IN_SCOPE / PARTIAL → same routing as _route_after_email_classifier
    """
    scope = state.get("scope_status", "IN_SCOPE")
    cat   = state.get("email_category", "other")

    if scope == "OUT_OF_SCOPE":
        logger.info("[Boundary] Route → Human_Review  (OUT_OF_SCOPE)")
        return "Human_Review"

    target = {
        "feature_request":  "Business_Analyst",
        "bug_report":       "Business_Analyst",
        "business_request": "Business_Analyst",
        "support_request":  "Support_Analyst",
        "other":            "Support_Analyst",
    }.get(cat, "Support_Analyst")

    logger.info("[Boundary] Route → %s  (scope=%s  cat=%s)", target, scope, cat)
    return target


# =============================================================================
# OUT-OF-SCOPE ESCALATION  (called from human_review node)
# =============================================================================

def build_out_of_scope_report(state: SystemState) -> dict:
    """
    Generate the structured OUT_OF_SCOPE escalation package.
    Called from human_review() when scope_status == 'OUT_OF_SCOPE'.
    """
    unknown  = state.get("unknown_entities", [])
    known    = state.get("known_entities",   [])
    coverage = state.get("entity_coverage",  0.0)
    boundary = state.get("boundary_report",  {})
    email_cat = state.get("email_category",  "other")

    unknown_md = (
        "\n".join(f"- **{e}**" for e in unknown)
        if unknown else "- *(không xác định được hệ thống nào)*"
    )
    known_md = (
        "\n".join(f"- {e}" for e in known)
        if known else "- *(không có entity nào khớp với project KB)*"
    )

    final_report = f"""\
## Investigation Status: OUT OF PROJECT SCOPE

**Entity Coverage:** {coverage:.0f}%  |  **Email Category:** {email_cat}

---

### Unknown Systems (not in project knowledge base)
{unknown_md}

### Known Systems (found in project)
{known_md}

---

### Reason
The requested system(s) are not available in the current project knowledge base.
Investigation cannot proceed without source code, architecture documentation,
or business documentation for the referenced system(s).

Proceeding without this information would produce hallucinated analysis —
which is not permitted by the system's knowledge boundary policy.

---

### Required Information
- Source code or codebase for the referenced external system(s)
- Architecture / system design documentation
- API specifications or integration contracts
- Business process documentation
- Integration or data-flow diagrams (if applicable)

---

### Investigation Note
> The investigation was automatically halted to prevent hallucinated analysis
> of systems outside the project knowledge boundary.
>
> **The following entities were not found in the project knowledge base:**
> {", ".join(unknown) if unknown else "—"}
>
> Please upload the relevant documentation and re-submit for analysis.
"""

    human_review_package = {
        "investigation_status": "OUT_OF_SCOPE",
        "scope_analysis":       boundary,
        "unknown_entities":     unknown,
        "known_entities":       known,
        "entity_coverage":      coverage,
        "action_required": (
            f"Upload source code / documentation for: {', '.join(unknown)}"
            if unknown else "Provide project documentation and re-submit"
        ),
    }

    logs = [
        f"[Boundary] OUT_OF_SCOPE — workflow terminated. coverage={coverage:.0f}%",
        f"[Boundary] Unknown entities blocked: {unknown}",
        "[Boundary] Action required: upload documentation for missing systems",
    ]

    return {
        "final_report":         final_report,
        "human_review_package": human_review_package,
        "investigation_logs":   logs,
    }


# =============================================================================
# CATALOG BUILDER  (called from kb_generator after each KB rebuild)
# =============================================================================

def build_entity_catalog(
    project_root:    Path | None = None,
    knowledge_root:  Path | None = None,
) -> dict[str, Any]:
    """
    Build known_entities.json by scanning:
      1. CLAUDE.md / README.md  — project-level system names
      2. Python source files    — service class names, route paths, logger names
      3. knowledge/ markdown    — headings → system/module names

    Writes to knowledge/cache/known_entities.json and hot-reloads the singleton.
    Returns the serialised catalog dict.
    """
    t0   = time.perf_counter()
    root = project_root   or _ROOT
    kb   = knowledge_root or (_ROOT / "knowledge")

    catalog: dict[str, set[str]] = {
        "systems":   set(),
        "modules":   set(),
        "services":  set(),
        "databases": set(),
        "apis":      set(),
    }

    # 1. CLAUDE.md + README.md
    for fname in ("CLAUDE.md", "README.md"):
        fpath = root / fname
        if fpath.exists():
            try:
                _scan_markdown(fpath.read_text(encoding="utf-8", errors="ignore"), catalog)
            except Exception:
                pass

    # 2. Python source files
    _skip_dirs = {"__pycache__", ".venv", "venv", "env", ".git",
                  "build", "dist", "node_modules", "dashboard_test"}
    for py_file in root.rglob("*.py"):
        if any(d in py_file.parts for d in _skip_dirs):
            continue
        try:
            _scan_python(py_file.read_text(encoding="utf-8", errors="ignore"), catalog)
        except Exception:
            pass

    # 3. Markdown docs inside knowledge/
    if kb.exists():
        for md_file in kb.rglob("*.md"):
            try:
                _scan_markdown(md_file.read_text(encoding="utf-8", errors="ignore"), catalog)
            except Exception:
                pass

    # Serialise
    out: dict[str, Any] = {k: sorted(v) for k, v in catalog.items()}
    out["built_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    _CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _CATALOG_PATH.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    total   = sum(len(v) for k, v in out.items() if isinstance(v, list))
    elapsed = round(time.perf_counter() - t0, 2)
    logger.info(
        "[Boundary] Catalog built: %d entities  elapsed=%.2fs → %s",
        total, elapsed, _CATALOG_PATH,
    )

    _catalog.reload()
    return out


# ── Catalog scanner helpers ───────────────────────────────────────────────────

_GENERIC_MD_HEADINGS: frozenset[str] = frozenset({
    "overview", "introduction", "setup", "installation", "usage", "configuration",
    "examples", "notes", "warning", "important", "license", "contributing",
    "table of contents", "getting started", "quick start", "requirements",
    "dependencies", "environment", "deployment", "testing", "debugging",
    "troubleshooting", "faq", "changelog", "roadmap", "todo", "commands",
    "architecture", "design", "implementation", "reference", "api reference",
    "how to", "why", "what", "when", "where", "summary", "description",
    "key constants", "observability", "environment setup", "output format",
    "entry point", "log", "logging", "state", "graph", "node", "edge",
    "knowledge base", "semantic cache", "automated ingestion", "workspace",
})


def _scan_python(text: str, catalog: dict[str, set[str]]) -> None:
    """Extract service names, routes, logger names from Python source."""
    # Service / Handler / Manager class names
    for m in re.finditer(
        r'\bclass\s+(\w+(?:Service|Handler|Manager|Router|Client|Provider|'
        r'Gateway|Connector|Repository|Controller|Adapter|Worker|Agent))\b',
        text,
    ):
        catalog["services"].add(m.group(1))

    # FastAPI / Flask route paths
    for m in re.finditer(
        r'@(?:router|app)\.(?:get|post|put|delete|patch)\s*\(\s*["\']([^"\']+)["\']',
        text,
    ):
        path = m.group(1)
        if path not in ("/", ""):
            catalog["apis"].add(path)

    # Logger names → module identifiers
    for m in re.finditer(r'getLogger\s*\(\s*["\']([^"\']+)["\']', text):
        name = m.group(1)
        parts = re.split(r'[._\-]', name)
        if parts and all(len(p) >= 2 for p in parts):
            catalog["modules"].add(" ".join(p.title() for p in parts))


def _scan_markdown(text: str, catalog: dict[str, set[str]]) -> None:
    """Extract system/module names from Markdown headings and inline code."""
    # H1-H3 headings → system names
    for m in re.finditer(r'^#{1,3}\s+(.+?)(?:\s+#+)?$', text, re.MULTILINE):
        heading = m.group(1).strip().strip("#").strip()
        lower   = heading.lower()
        if 3 < len(heading) <= 60 and lower not in _GENERIC_MD_HEADINGS:
            if not _is_noise_phrase(heading):
                catalog["systems"].add(heading)

    # Inline code with service/manager names
    for m in re.finditer(
        r'`([A-Z][a-zA-Z]+(?:Service|Manager|Handler|API|Client|Module|Node|Router))`',
        text,
    ):
        catalog["services"].add(m.group(1))
