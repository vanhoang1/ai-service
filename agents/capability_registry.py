"""
agents/capability_registry.py — Investigation Capability Registry (Phase 12/16).

Design contract:
  - Coordinator knows CAPABILITIES, not agents.
  - Each capability has exactly one registered implementation at runtime.
  - Plugin loader calls register_implementation() to wire agents in.
  - Coordinator calls capabilities_for_category() → build_execution_steps() → execute via impl.
  - Adding a new capability (e.g. SecurityAnalysis) requires ONLY a new CAPABILITY_REGISTRY entry
    + a plugin file.  coordinator never changes.

Capability lifecycle:
  CAPABILITY_REGISTRY  ← static definition (what is possible)
  _IMPLEMENTATIONS     ← runtime binding (who does it)
  build_execution_steps() ← what to run for this investigation
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger("capability_registry")


# =============================================================================
# CAPABILITY SPEC — static, compile-time definition
# =============================================================================

@dataclass(frozen=True)
class CapabilitySpec:
    """Describes what a capability IS, independent of who implements it."""

    name:            str            # unique key: "business_analysis"
    display_name:    str            # "Business Analysis"
    description:     str

    # Which email categories require this capability
    required_for: frozenset[str] = field(default_factory=frozenset)
    # Which email categories can optionally benefit from this capability
    optional_for: frozenset[str] = field(default_factory=frozenset)

    # Execution ordering
    stage:            int  = 10     # lower = earlier; 10=analysis, 20=evidence, 30=root_cause, 40=review, 50=output
    can_run_parallel: bool = False  # can this run concurrently with same-stage capabilities?

    # Dependency by capability name — must complete before this runs
    depends_on: frozenset[str] = field(default_factory=frozenset)

    # Whether coordinator must merge this output before dispatching next step
    requires_coordinator_merge: bool = True

    # Plan key used in investigation_plan dict (backward compat with admin_subgraph)
    plan_key: str = ""


# =============================================================================
# CAPABILITY REGISTRY — source of truth for all investigation capabilities
# =============================================================================

CAPABILITY_REGISTRY: dict[str, CapabilitySpec] = {

    "business_analysis": CapabilitySpec(
        name="business_analysis",
        display_name="Business Analysis",
        description="Analyse business domain, affected features, business risks and impact",
        required_for=frozenset({
            "bug_report", "feature_request", "support_request",
            "architecture_review", "investigation_request", "general_question",
        }),
        optional_for=frozenset(),
        stage=10,
        can_run_parallel=True,
        depends_on=frozenset(),
        plan_key="business_analyst",
    ),

    "support_analysis": CapabilitySpec(
        name="support_analysis",
        display_name="Support Analysis",
        description="Analyse customer impact, support history, workarounds",
        required_for=frozenset({
            "bug_report", "support_request", "investigation_request",
        }),
        optional_for=frozenset({"feature_request"}),
        stage=10,
        can_run_parallel=True,
        depends_on=frozenset(),
        plan_key="support_analyst",
    ),

    "technical_analysis": CapabilitySpec(
        name="technical_analysis",
        display_name="Technical Analysis",
        description="Analyse code impact, affected modules, architecture implications",
        required_for=frozenset({
            "bug_report", "feature_request", "architecture_review",
            "investigation_request",
        }),
        optional_for=frozenset({"support_request"}),
        stage=10,
        can_run_parallel=True,
        depends_on=frozenset(),
        plan_key="technical_analyst",
    ),

    "evidence_collection": CapabilitySpec(
        name="evidence_collection",
        display_name="Evidence Collection",
        description="Gather, score, and structure evidence from analyst outputs",
        required_for=frozenset({
            "bug_report", "feature_request", "architecture_review",
            "investigation_request",
        }),
        optional_for=frozenset({"support_request"}),
        stage=20,
        can_run_parallel=False,
        depends_on=frozenset({"business_analysis", "technical_analysis"}),
        plan_key="evidence_collector",
    ),

    "root_cause_analysis": CapabilitySpec(
        name="root_cause_analysis",
        display_name="Root Cause Analysis",
        description="Derive candidate root causes from evidence",
        required_for=frozenset({
            "bug_report", "investigation_request",
        }),
        optional_for=frozenset({"feature_request", "architecture_review"}),
        stage=30,
        can_run_parallel=False,
        depends_on=frozenset({"evidence_collection"}),
        plan_key="root_cause_analyzer",
    ),

    "global_review": CapabilitySpec(
        name="global_review",
        display_name="Global Review",
        description="Score investigation completeness, writing quality, and consistency",
        required_for=frozenset({
            "bug_report", "feature_request", "support_request",
            "architecture_review", "investigation_request", "general_question",
        }),
        optional_for=frozenset(),
        stage=40,
        can_run_parallel=False,
        depends_on=frozenset({"root_cause_analysis", "evidence_collection"}),
        plan_key="global_reviewer",
    ),

    "report_generation": CapabilitySpec(
        name="report_generation",
        display_name="Report Generation",
        description="Produce final 9-section investigation report",
        required_for=frozenset({
            "bug_report", "feature_request", "support_request",
            "architecture_review", "investigation_request", "general_question",
        }),
        optional_for=frozenset(),
        stage=50,
        can_run_parallel=False,
        depends_on=frozenset({"global_review"}),
        plan_key="reporter",
    ),

    # ── Future capabilities — add here, coordinator never changes ─────────────

    "architecture_analysis": CapabilitySpec(
        name="architecture_analysis",
        display_name="Architecture Analysis",
        description="Deep architecture review: coupling, scalability, design patterns",
        required_for=frozenset({"architecture_review"}),
        optional_for=frozenset({"feature_request", "investigation_request"}),
        stage=10,
        can_run_parallel=True,
        depends_on=frozenset(),
        plan_key="architecture_analyst",
    ),

    "security_analysis": CapabilitySpec(
        name="security_analysis",
        display_name="Security Analysis",
        description="OWASP threat model, vulnerability assessment",
        required_for=frozenset(),
        optional_for=frozenset({
            "bug_report", "feature_request", "architecture_review",
        }),
        stage=10,
        can_run_parallel=True,
        depends_on=frozenset(),
        plan_key="security_analyst",
    ),

    "performance_analysis": CapabilitySpec(
        name="performance_analysis",
        display_name="Performance Analysis",
        description="Latency, throughput, resource consumption analysis",
        required_for=frozenset(),
        optional_for=frozenset({
            "bug_report", "architecture_review", "investigation_request",
        }),
        stage=10,
        can_run_parallel=True,
        depends_on=frozenset(),
        plan_key="performance_analyst",
    ),

    "compliance_analysis": CapabilitySpec(
        name="compliance_analysis",
        display_name="Compliance Analysis",
        description="Regulatory and policy compliance review",
        required_for=frozenset(),
        optional_for=frozenset({
            "feature_request", "architecture_review",
        }),
        stage=10,
        can_run_parallel=True,
        depends_on=frozenset(),
        plan_key="compliance_analyst",
    ),
}


# =============================================================================
# IMPLEMENTATION BINDING — runtime, populated by plugin loader
# =============================================================================

@dataclass
class CapabilityImplementation:
    """Runtime binding: a capability → concrete handler."""

    capability_name: str
    handler:         Callable        # async or sync function matching LangGraph node signature
    node_name:       str             # LangGraph node name (e.g. "Business_Analyst")
    version:         str  = "1.0"
    description:     str  = ""
    metadata:        dict = field(default_factory=dict)


# Singleton implementation table — populated by register_implementation()
_IMPLEMENTATIONS: dict[str, CapabilityImplementation] = {}


def register_implementation(
    capability_name: str,
    handler:         Callable,
    node_name:       str,
    version:         str  = "1.0",
    description:     str  = "",
    metadata:        Optional[dict] = None,
) -> None:
    """Register a concrete implementation for a capability.

    Called by each plugin's register(registry) function.
    Overwrites any previously registered implementation for the same capability.
    """
    if capability_name not in CAPABILITY_REGISTRY:
        logger.warning(
            "register_implementation: unknown capability '%s' — will be registered "
            "but cannot appear in plans until added to CAPABILITY_REGISTRY",
            capability_name,
        )
    _IMPLEMENTATIONS[capability_name] = CapabilityImplementation(
        capability_name=capability_name,
        handler=handler,
        node_name=node_name,
        version=version,
        description=description,
        metadata=metadata or {},
    )
    logger.debug("Registered: %s → %s (v%s)", capability_name, node_name, version)


def get_implementation(capability_name: str) -> Optional[CapabilityImplementation]:
    """Return the registered implementation for a capability, or None."""
    return _IMPLEMENTATIONS.get(capability_name)


def has_implementation(capability_name: str) -> bool:
    return capability_name in _IMPLEMENTATIONS


def all_implementations() -> dict[str, CapabilityImplementation]:
    return dict(_IMPLEMENTATIONS)


# =============================================================================
# CAPABILITY QUERY API — used by Coordinator and Planner
# =============================================================================

def capabilities_for_category(
    category: str,
    include_optional: bool = False,
) -> list[str]:
    """Return capability names needed for the given email category.

    Returns capabilities where category is in required_for (and optionally optional_for),
    ordered by stage then name for determinism.
    """
    result: list[str] = []
    for name, spec in CAPABILITY_REGISTRY.items():
        in_required = category in spec.required_for
        in_optional = include_optional and category in spec.optional_for
        if in_required or in_optional:
            result.append(name)
    return sorted(result, key=lambda n: (CAPABILITY_REGISTRY[n].stage, n))


def get_spec(capability_name: str) -> Optional[CapabilitySpec]:
    return CAPABILITY_REGISTRY.get(capability_name)


def is_allowed_for(capability_name: str, category: str) -> bool:
    spec = CAPABILITY_REGISTRY.get(capability_name)
    if not spec:
        return False
    return category in spec.required_for or category in spec.optional_for


# =============================================================================
# PLAN BUILDING — produces ordered steps for Coordinator / Planner
# =============================================================================

@dataclass
class ExecutionStep:
    """One step in an investigation execution plan."""

    step_id:          str               # "step_01"
    capability:       str               # "business_analysis"
    display_name:     str               # "Business Analysis"
    depends_on_steps: list[str]         # step_ids of prerequisite steps
    can_run_parallel: bool
    stage:            int
    priority:         str               # "HIGH" | "MEDIUM" | "LOW"
    plan_key:         str               # backward-compat key for investigation_plan dict
    node_name:        str               # resolved LangGraph node name (empty if no impl yet)
    context_hint:     str               # why this step is in the plan

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id":          self.step_id,
            "capability":       self.capability,
            "display_name":     self.display_name,
            "depends_on_steps": self.depends_on_steps,
            "can_run_parallel": self.can_run_parallel,
            "stage":            self.stage,
            "priority":         self.priority,
            "plan_key":         self.plan_key,
            "node_name":        self.node_name,
            "context_hint":     self.context_hint,
        }


def build_execution_steps(
    category:      str,
    scope_status:  str  = "IN_SCOPE",
    required_only: bool = True,
) -> list[ExecutionStep]:
    """
    Build an ordered list of ExecutionSteps for a given category and scope.

    Returns steps in dependency-aware execution order.
    OUT_OF_SCOPE returns empty list (coordinator routes to Human_Review directly).
    """
    if scope_status == "OUT_OF_SCOPE":
        return []

    capability_names = capabilities_for_category(
        category, include_optional=not required_only
    )

    # Build step index (capability_name → step)
    step_map: dict[str, ExecutionStep] = {}
    counter = 0

    # Sort by stage to assign step IDs in order
    ordered = sorted(capability_names, key=lambda n: (CAPABILITY_REGISTRY[n].stage, n))

    for cap_name in ordered:
        spec = CAPABILITY_REGISTRY[cap_name]
        impl = get_implementation(cap_name)
        counter += 1
        step_id = f"step_{counter:02d}"

        # Resolve which step IDs the dependencies map to
        dep_steps: list[str] = []
        for dep_cap in spec.depends_on:
            if dep_cap in step_map:
                dep_steps.append(step_map[dep_cap].step_id)

        priority = "HIGH" if spec.stage <= 10 else ("MEDIUM" if spec.stage <= 30 else "LOW")

        step_map[cap_name] = ExecutionStep(
            step_id=step_id,
            capability=cap_name,
            display_name=spec.display_name,
            depends_on_steps=dep_steps,
            can_run_parallel=spec.can_run_parallel,
            stage=spec.stage,
            priority=priority,
            plan_key=spec.plan_key or cap_name,
            node_name=impl.node_name if impl else "",
            context_hint=f"Required for {category}: {spec.description}",
        )

    return list(step_map.values())


def node_name_for_capability(capability_name: str) -> str:
    """Return the LangGraph node name for a capability, or '' if no impl registered."""
    impl = get_implementation(capability_name)
    return impl.node_name if impl else ""


def plan_key_to_capability(plan_key: str) -> Optional[str]:
    """Reverse lookup: plan_key → capability_name (for backward compat)."""
    for name, spec in CAPABILITY_REGISTRY.items():
        if spec.plan_key == plan_key:
            return name
    return None


def validate_node_access(node_name: str, category: str) -> bool:
    """Return True if node_name is an allowed implementation for the given category."""
    for cap_name in capabilities_for_category(category):
        impl = get_implementation(cap_name)
        if impl and impl.node_name == node_name:
            return True
    return False


def registry_summary() -> dict[str, Any]:
    """Return human-readable summary of capabilities and their implementation status."""
    result = {}
    for name, spec in CAPABILITY_REGISTRY.items():
        impl = _IMPLEMENTATIONS.get(name)
        result[name] = {
            "display_name":    spec.display_name,
            "stage":           spec.stage,
            "required_for":    sorted(spec.required_for),
            "has_impl":        impl is not None,
            "impl_node":       impl.node_name if impl else None,
            "impl_version":    impl.version if impl else None,
        }
    return result
