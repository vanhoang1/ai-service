"""
catalog/models.py — Pydantic models for the Project Knowledge Catalog (PKC).

Every entity has a canonical schema:
  id            — deterministic SHA-1 hash (12 hex chars)
  name          — human-readable identifier
  type          — EntityType enum
  source_file   — relative path to originating file (if known)
  source_line   — line number (if known)
  description   — one-sentence description
  confidence    — 0.0–1.0 (how confident the extractor is)
  discovered_by — name of the extractor class
  metadata      — arbitrary extra fields (type-specific)
"""
from __future__ import annotations

import hashlib
import time
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# =============================================================================
# ENTITY TYPE ENUM
# =============================================================================

class EntityType(str, Enum):
    # Project structure
    PROJECT        = "project"
    SYSTEM         = "system"
    APPLICATION    = "application"
    MODULE         = "module"
    PACKAGE        = "package"
    FOLDER         = "folder"
    FILE_PATH      = "file_path"

    # Code artefacts
    SERVICE        = "service"
    CONTROLLER     = "controller"
    REPOSITORY     = "repository"
    ENTITY_MODEL   = "entity_model"
    USE_CASE       = "use_case"

    # API surface
    ROUTE          = "route"
    API_ENDPOINT   = "api_endpoint"

    # Data layer
    DATABASE_TABLE = "database_table"

    # Async / background
    JOB            = "job"
    CRON           = "cron"
    QUEUE          = "queue"
    WORKER         = "worker"

    # Events / messaging
    EVENT_NAME     = "event_name"
    MESSAGE_TOPIC  = "message_topic"

    # Type definitions
    ENUM_CLASS     = "enum_class"
    ENUM_VALUE     = "enum_value"

    # Configuration
    CONFIG         = "config"
    ENV_VAR        = "env_var"

    # External / 3rd-party
    INTEGRATION    = "integration"
    DEPENDENCY     = "dependency"

    # Business
    BUSINESS_DOMAIN   = "business_domain"
    BUSINESS_FEATURE  = "business_feature"
    PERMISSION        = "permission"
    ROLE              = "role"

    # Process
    WORKFLOW       = "workflow"
    SEQUENCE_FLOW  = "sequence_flow"


# Map EntityType → JSON output file (for grouping)
ENTITY_FILE_MAP: dict[EntityType, str] = {
    EntityType.PROJECT:          "project.json",
    EntityType.SYSTEM:           "systems.json",
    EntityType.APPLICATION:      "systems.json",
    EntityType.MODULE:           "modules.json",
    EntityType.PACKAGE:          "modules.json",
    EntityType.SERVICE:          "services.json",
    EntityType.CONTROLLER:       "controllers.json",
    EntityType.REPOSITORY:       "services.json",
    EntityType.ENTITY_MODEL:     "entities.json",
    EntityType.USE_CASE:         "entities.json",
    EntityType.ROUTE:            "routes.json",
    EntityType.API_ENDPOINT:     "routes.json",
    EntityType.DATABASE_TABLE:   "database.json",
    EntityType.JOB:              "services.json",
    EntityType.CRON:             "services.json",
    EntityType.QUEUE:            "services.json",
    EntityType.WORKER:           "services.json",
    EntityType.EVENT_NAME:       "entities.json",
    EntityType.MESSAGE_TOPIC:    "entities.json",
    EntityType.ENUM_CLASS:       "entities.json",
    EntityType.ENUM_VALUE:       "entities.json",
    EntityType.CONFIG:           "entities.json",
    EntityType.ENV_VAR:          "entities.json",
    EntityType.INTEGRATION:      "integrations.json",
    EntityType.DEPENDENCY:       "integrations.json",
    EntityType.BUSINESS_DOMAIN:  "business_features.json",
    EntityType.BUSINESS_FEATURE: "business_features.json",
    EntityType.PERMISSION:       "business_features.json",
    EntityType.ROLE:             "business_features.json",
    EntityType.WORKFLOW:         "architecture.json",
    EntityType.SEQUENCE_FLOW:    "architecture.json",
    EntityType.FOLDER:           "modules.json",
    EntityType.FILE_PATH:        "modules.json",
}


def make_entity_id(entity_type: str, name: str, source_file: str = "") -> str:
    """Deterministic 12-char hex ID from type+name+file."""
    key = f"{entity_type}:{name}:{source_file}"
    return hashlib.sha1(key.encode()).hexdigest()[:12]


# =============================================================================
# ENTITY MODEL
# =============================================================================

class Entity(BaseModel):
    """Canonical entity record in the Project Knowledge Catalog."""

    id:            str
    name:          str
    type:          EntityType
    source_file:   Optional[str]          = None
    source_line:   Optional[int]          = None
    description:   Optional[str]          = None
    confidence:    float                  = Field(default=1.0, ge=0.0, le=1.0)
    discovered_by: str                    = "unknown"
    metadata:      dict[str, Any]         = Field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        name: str,
        type: EntityType,
        source_file: str = "",
        source_line: Optional[int] = None,
        description: Optional[str] = None,
        confidence: float = 1.0,
        discovered_by: str = "unknown",
        **metadata: Any,
    ) -> "Entity":
        return cls(
            id=make_entity_id(type.value, name, source_file),
            name=name,
            type=type,
            source_file=source_file or None,
            source_line=source_line,
            description=description,
            confidence=confidence,
            discovered_by=discovered_by,
            metadata=metadata,
        )


# =============================================================================
# GRAPH MODELS
# =============================================================================

class GraphNode(BaseModel):
    id:       str
    name:     str
    type:     str
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source:       str
    target:       str
    relationship: str    # "calls" | "imports" | "depends_on" | "extends" | "uses"
    weight:       float  = 1.0
    metadata:     dict[str, Any] = Field(default_factory=dict)


class Graph(BaseModel):
    name:  str
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)

    def add_node(self, node: GraphNode) -> None:
        if not any(n.id == node.id for n in self.nodes):
            self.nodes.append(node)

    def add_edge(self, source_id: str, target_id: str, relationship: str,
                 weight: float = 1.0, **meta: Any) -> None:
        self.edges.append(GraphEdge(
            source=source_id, target=target_id,
            relationship=relationship, weight=weight, metadata=meta,
        ))

    def node_ids(self) -> set[str]:
        return {n.id for n in self.nodes}


# =============================================================================
# MANIFEST + STATISTICS
# =============================================================================

class CatalogManifest(BaseModel):
    version:               str           = "1.0"
    build_time:            str           = ""
    git_commit:            Optional[str] = None
    kb_version:            Optional[str] = None
    embedding_model:       Optional[str] = None
    chunk_count:           int           = 0
    vector_count:          int           = 0
    project_name:          str           = "unknown"
    source_files_scanned:  int           = 0
    build_duration_s:      float         = 0.0
    catalog_path:          str           = ""

    @classmethod
    def now(cls) -> "CatalogManifest":
        return cls(build_time=time.strftime("%Y-%m-%dT%H:%M:%S"))


class CatalogStatistics(BaseModel):
    project:           str = "unknown"
    systems:           int = 0
    modules:           int = 0
    services:          int = 0
    controllers:       int = 0
    routes:            int = 0
    api_endpoints:     int = 0
    database_tables:   int = 0
    entity_models:     int = 0
    repositories:      int = 0
    workers:           int = 0
    integrations:      int = 0
    business_features: int = 0
    workflows:         int = 0
    env_vars:          int = 0
    total_entities:    int = 0
    source_files:      int = 0

    @classmethod
    def from_entities(cls, entities: list[Entity], project_name: str = "unknown",
                      source_files: int = 0) -> "CatalogStatistics":
        counts: dict[EntityType, int] = {}
        for e in entities:
            counts[e.type] = counts.get(e.type, 0) + 1
        return cls(
            project=project_name,
            systems=counts.get(EntityType.SYSTEM, 0) + counts.get(EntityType.APPLICATION, 0),
            modules=counts.get(EntityType.MODULE, 0) + counts.get(EntityType.PACKAGE, 0),
            services=counts.get(EntityType.SERVICE, 0),
            controllers=counts.get(EntityType.CONTROLLER, 0),
            routes=counts.get(EntityType.ROUTE, 0) + counts.get(EntityType.API_ENDPOINT, 0),
            api_endpoints=counts.get(EntityType.API_ENDPOINT, 0),
            database_tables=counts.get(EntityType.DATABASE_TABLE, 0),
            entity_models=counts.get(EntityType.ENTITY_MODEL, 0),
            repositories=counts.get(EntityType.REPOSITORY, 0),
            workers=counts.get(EntityType.WORKER, 0) + counts.get(EntityType.JOB, 0),
            integrations=counts.get(EntityType.INTEGRATION, 0),
            business_features=counts.get(EntityType.BUSINESS_FEATURE, 0),
            workflows=counts.get(EntityType.WORKFLOW, 0),
            env_vars=counts.get(EntityType.ENV_VAR, 0),
            total_entities=len(entities),
            source_files=source_files,
        )
