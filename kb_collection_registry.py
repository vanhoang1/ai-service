"""
kb_collection_registry.py — Central registry for ALL ChromaDB collections.

Phase 10 contract:
  Adding a new collection requires ONLY one change:
    Add a CollectionSpec entry to REGISTRY below.

  Nothing else changes:
    - vector_store._resolve_store()   reads REGISTRY dynamically
    - kb_registry._validate_directory() iterates REGISTRY
    - api/v1/kb._chroma_stats()       iterates REGISTRY
    - dashboard collection cards       iterate REGISTRY
    - agents/kb_retrieval_policy       enforces REGISTRY.allowed_retrieval_nodes
    - kb_generator._SUBDIR_COLLECTION  is derived from REGISTRY at import time
    - kb_smoke_tests                   drives tests from REGISTRY

Usage:
    from kb_collection_registry import REGISTRY, get_spec, investigation_collection_names

    spec = get_spec("business_collection")
    spec.display_name              # "Business"
    spec.is_investigation_target   # True
    spec.forbidden_content_terms   # ("langgraph", ...)

    investigation_collection_names()   # ["business_collection", "technical_collection", "source_code_collection"]
    all_collection_names()             # all 4 (including "prompt_collection")
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CollectionSpec:
    """Descriptor for one ChromaDB collection.

    All fields are immutable so specs can be used as dict keys if needed.
    """
    # ── Identity ──────────────────────────────────────────────────────────────
    name:          str    # must match ChromaDB collection_name exactly
    display_name:  str    # shown in dashboard / logs / API responses
    display_color: str    # CSS hex color used in dashboard badges
    description:   str    # one-line description shown in tooltips

    # ── Ingestion routing ─────────────────────────────────────────────────────
    ingestion_subdirs:    tuple[str, ...]  # knowledge/ subdirs routed to this collection
    ingestion_extensions: frozenset[str]  # file extensions for data_pipeline scan

    # ── Retrieval policy ──────────────────────────────────────────────────────
    is_investigation_target: bool
    # True  → collection IS included in normal investigation retrieval
    # False → collection is ISOLATED; normal agents must never query it
    #          Only nodes explicitly listed in allowed_retrieval_nodes may access it

    allowed_retrieval_nodes: frozenset[str]
    # Empty frozenset = all nodes are allowed (for is_investigation_target collections)
    # Non-empty = strict allowlist; attempt by unlisted node logs a warning

    default_top_k: int  # default n_results for this collection

    # ── Post-rebuild content validation (Phase 8) ─────────────────────────────
    forbidden_content_terms: tuple[str, ...]
    # Terms that MUST NOT appear in chunk text for this collection.
    # If found after rebuild → warning in kb_registry validation output.

    # ── Extra metadata fields for this collection ─────────────────────────────
    extra_metadata_fields: tuple[str, ...]
    # Fields kb_generator adds on top of the base set
    # (source_type, document_type, module, source_file, doc_file, collection).


# =============================================================================
# REGISTRY  ← ONLY FILE THAT NEEDS TO CHANGE WHEN ADDING A NEW COLLECTION
# =============================================================================

REGISTRY: dict[str, CollectionSpec] = {

    "business_collection": CollectionSpec(
        name="business_collection",
        display_name="Business",
        display_color="#60a5fa",
        description="Business requirements, SOP, manuals, business rules, Excel",
        ingestion_subdirs=("business", "docs", "manual", "spec", "SOP", "Requirement"),
        ingestion_extensions=frozenset({".txt", ".md", ".pdf", ".xlsx", ".xls"}),
        is_investigation_target=True,
        allowed_retrieval_nodes=frozenset(),   # all nodes allowed
        default_top_k=5,
        forbidden_content_terms=(
            "langgraph", "stategraph", "add_node", "add_edge",
            "investigation_coordinator", "system_prompt",
        ),
        extra_metadata_fields=(),
    ),

    "technical_collection": CollectionSpec(
        name="technical_collection",
        display_name="Technical",
        display_color="#34d399",
        description="Architecture docs, API catalog, DB schemas, generated module docs",
        ingestion_subdirs=("technical", "api", "database", "architecture", "generated"),
        ingestion_extensions=frozenset({".md", ".txt", ".pdf"}),
        is_investigation_target=True,
        allowed_retrieval_nodes=frozenset(),   # all nodes allowed
        default_top_k=5,
        forbidden_content_terms=(
            "system_prompt", "planning_prompt", "developer_prompt",
            "review_prompt",
        ),
        extra_metadata_fields=(),
    ),

    "source_code_collection": CollectionSpec(
        name="source_code_collection",
        display_name="Source Code",
        display_color="#f97316",
        description="Raw source code: controllers, services, repositories, SQL",
        ingestion_subdirs=(),   # data_pipeline scans CODE_DIR directly (not knowledge/)
        ingestion_extensions=frozenset({".py", ".js", ".ts", ".cs", ".java", ".sql"}),
        is_investigation_target=True,
        allowed_retrieval_nodes=frozenset(),   # all nodes allowed
        default_top_k=5,
        forbidden_content_terms=(
            "system_prompt", "planning_prompt",
        ),
        extra_metadata_fields=(),
    ),

    "prompt_collection": CollectionSpec(
        name="prompt_collection",
        display_name="Prompt",
        display_color="#a855f7",
        description="Agent prompts, workflow templates, LangGraph flow docs — isolated from normal retrieval",
        ingestion_subdirs=("workflows", "prompts", "playbooks", "system_prompts"),
        ingestion_extensions=frozenset({".md", ".txt", ".py"}),
        is_investigation_target=False,   # NEVER in normal investigation retrieval
        allowed_retrieval_nodes=frozenset({
            "Investigation_Coordinator",
            "Prompt_Manager",
            "Workflow_Planner",
            "Agent_Builder",
            "Prompt_Optimizer",
        }),
        default_top_k=3,
        forbidden_content_terms=(
            "Requirement",
            "Business Rule",
            "POS Manual",
            "chính sách đổi trả",
            "quy trình bán hàng",
        ),
        extra_metadata_fields=(
            "prompt_type",    # "workflow" | "agent" | "system_prompt" | "developer_prompt" | "planning_prompt" | "review_prompt"
            "graph",          # e.g. "investigation_graph"
            "graph_node",     # primary LangGraph node this doc describes
            "stage",          # "init" | "planning" | "dispatch" | "validate" | "analysis"
            "owner",          # agent that owns / uses this prompt
            "version",        # semantic version string e.g. "1.0"
        ),
    ),

}


# =============================================================================
# DERIVED CONSTANTS  (computed once from REGISTRY at import time)
# =============================================================================

# Map alias → canonical name used by _resolve_store()
_COLLECTION_ALIASES: dict[str, str] = {
    "business":    "business_collection",
    "technical":   "technical_collection",
    "code":        "source_code_collection",
    "source_code": "source_code_collection",
    "prompt":      "prompt_collection",
}

# knowledge/ subdir → collection name (built from registry ingestion_subdirs)
SUBDIR_TO_COLLECTION: dict[str, str] = {
    subdir: spec.name
    for spec in REGISTRY.values()
    for subdir in spec.ingestion_subdirs
}


# =============================================================================
# ACCESSORS
# =============================================================================

def get_spec(name: str) -> CollectionSpec:
    """Return spec for `name`, resolving aliases. Raises ValueError if unknown."""
    canonical = _COLLECTION_ALIASES.get(name.lower().strip(), name.lower().strip())
    spec = REGISTRY.get(canonical)
    if spec is None:
        raise ValueError(
            f"Unknown collection '{name}'. "
            f"Registered: {', '.join(REGISTRY)}. "
            f"Aliases: {', '.join(_COLLECTION_ALIASES)}."
        )
    return spec


def resolve_name(name: str) -> str:
    """Resolve a short alias to the canonical collection name."""
    return _COLLECTION_ALIASES.get(name.lower().strip(), name.lower().strip())


def all_collection_names() -> list[str]:
    """All registered collection names in definition order."""
    return list(REGISTRY.keys())


def investigation_collection_names() -> list[str]:
    """Collections that participate in normal investigation retrieval."""
    return [n for n, s in REGISTRY.items() if s.is_investigation_target]


def isolated_collection_names() -> list[str]:
    """Collections that are isolated from normal investigation retrieval."""
    return [n for n, s in REGISTRY.items() if not s.is_investigation_target]


def allowed_for_node(node_name: str) -> list[str]:
    """Return all collection names that `node_name` is permitted to access."""
    result = []
    for cname, spec in REGISTRY.items():
        if not spec.allowed_retrieval_nodes or node_name in spec.allowed_retrieval_nodes:
            result.append(cname)
    return result


def is_allowed(node_name: str, collection_name: str) -> bool:
    """Return True if `node_name` is allowed to access `collection_name`."""
    spec = REGISTRY.get(resolve_name(collection_name))
    if spec is None:
        return False
    return (not spec.allowed_retrieval_nodes) or (node_name in spec.allowed_retrieval_nodes)


def validate_node_access(node_name: str, collection_name: str) -> None:
    """
    Raise PermissionError if `node_name` is not allowed to access `collection_name`.
    Called by typed retrieval classes in agents/kb_retrieval_policy.py.
    In production, catches the error and logs a warning instead of crashing.
    """
    if not is_allowed(node_name, collection_name):
        spec = get_spec(collection_name)
        raise PermissionError(
            f"Node '{node_name}' is NOT allowed to access {collection_name}. "
            f"Allowed nodes: {sorted(spec.allowed_retrieval_nodes) or 'all'}."
        )
