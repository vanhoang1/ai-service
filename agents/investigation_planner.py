"""
agents/investigation_planner.py — Investigation Planner Engine (Phase 12).

Design contract:
  - Coordinator calls plan_investigation() ONCE at the start.
  - Returns an ExecutionPlan with ordered PlanSteps.
  - Coordinator executes the plan step-by-step — never decides itself.
  - Adding a new capability → new step appears automatically.
  - Planner may call an LLM for complex adaptive plans; falls back to rule-based.

Plan step lifecycle inside InvestigationState:
  investigation_plan = {
      "plan_id":   str,
      "steps":     [step.to_dict() for step in plan.steps],
      "pending":   [step_id, ...],
      "running":   [step_id, ...],
      "completed": [step_id, ...],
      "skipped":   [step_id, ...],
      "retrying":  [step_id, ...],
      "current":   step_id | None,
      "stage":     int,
      "rationale": str,
  }
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from agents.capability_registry import (
    CAPABILITY_REGISTRY,
    ExecutionStep,
    build_execution_steps,
    capabilities_for_category,
    get_implementation,
)

logger = logging.getLogger("investigation_planner")


# =============================================================================
# PLAN DATA TYPES
# =============================================================================

@dataclass
class PlanStep:
    """One step in an investigation plan, with full context for the coordinator."""

    step_id:          str
    capability:       str            # "business_analysis"
    display_name:     str            # "Business Analysis"
    depends_on_steps: list[str]      # step_ids that must complete first
    can_run_parallel: bool
    stage:            int
    priority:         str            # "HIGH" | "MEDIUM" | "LOW"
    plan_key:         str            # backward-compat key for _PLAN_KEY_TO_NODE
    node_name:        str            # LangGraph node name resolved from registry
    context_hint:     str            # why this step is in the plan
    status:           str  = "pending"   # "pending"|"running"|"completed"|"skipped"|"retrying"
    retry_count:      int  = 0
    started_at:       Optional[float] = None
    finished_at:      Optional[float] = None
    output_summary:   str  = ""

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
            "status":           self.status,
            "retry_count":      self.retry_count,
        }

    @classmethod
    def from_execution_step(cls, es: ExecutionStep) -> "PlanStep":
        return cls(
            step_id=es.step_id,
            capability=es.capability,
            display_name=es.display_name,
            depends_on_steps=es.depends_on_steps,
            can_run_parallel=es.can_run_parallel,
            stage=es.stage,
            priority=es.priority,
            plan_key=es.plan_key,
            node_name=es.node_name,
            context_hint=es.context_hint,
        )


@dataclass
class ExecutionPlan:
    """Complete, ordered investigation plan for one investigation."""

    plan_id:                str
    category:               str
    scope_status:           str
    steps:                  list[PlanStep]
    rationale:              str
    estimated_token_budget: int
    created_at:             float = field(default_factory=time.time)

    # ── Step queries ──────────────────────────────────────────────────────────

    def next_step(self, completed_ids: list[str], skipped_ids: list[str] | None = None) -> Optional[PlanStep]:
        """Return the next runnable step: all dependencies completed, status pending."""
        done = set(completed_ids) | set(skipped_ids or [])
        for step in self.steps:
            if step.status not in ("pending", "retrying"):
                continue
            if all(dep in done for dep in step.depends_on_steps):
                return step
        return None

    def runnable_parallel(self, completed_ids: list[str], skipped_ids: list[str] | None = None) -> list[PlanStep]:
        """Return all steps that CAN run now (deps met) and allow parallel execution."""
        done = set(completed_ids) | set(skipped_ids or [])
        result = []
        for step in self.steps:
            if step.status not in ("pending", "retrying"):
                continue
            if not step.can_run_parallel:
                continue
            if all(dep in done for dep in step.depends_on_steps):
                result.append(step)
        return result

    def mark_completed(self, step_id: str, output_summary: str = "") -> None:
        for step in self.steps:
            if step.step_id == step_id:
                step.status = "completed"
                step.finished_at = time.time()
                step.output_summary = output_summary
                return

    def mark_skipped(self, step_id: str) -> None:
        for step in self.steps:
            if step.step_id == step_id:
                step.status = "skipped"
                return

    def mark_retrying(self, step_id: str) -> None:
        for step in self.steps:
            if step.step_id == step_id:
                step.status = "retrying"
                step.retry_count += 1
                return

    def is_complete(self) -> bool:
        """True when all steps are completed or skipped."""
        return all(s.status in ("completed", "skipped") for s in self.steps)

    def pending_count(self) -> int:
        return sum(1 for s in self.steps if s.status == "pending")

    def by_capability(self, capability: str) -> Optional[PlanStep]:
        return next((s for s in self.steps if s.capability == capability), None)

    def by_plan_key(self, plan_key: str) -> Optional[PlanStep]:
        return next((s for s in self.steps if s.plan_key == plan_key), None)

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize to the investigation_plan dict stored in InvestigationState."""
        completed = [s.step_id for s in self.steps if s.status == "completed"]
        skipped   = [s.step_id for s in self.steps if s.status == "skipped"]
        pending   = [s.step_id for s in self.steps if s.status == "pending"]
        retrying  = [s.step_id for s in self.steps if s.status == "retrying"]
        running   = [s.step_id for s in self.steps if s.status == "running"]

        nxt = self.next_step(completed, skipped)
        return {
            "plan_id":   self.plan_id,
            "steps":     [s.to_dict() for s in self.steps],
            "pending":   pending,
            "running":   running,
            "completed": completed,
            "skipped":   skipped,
            "retrying":  retrying,
            "current":   nxt.step_id if nxt else None,
            "stage":     nxt.stage if nxt else 99,
            "rationale": self.rationale,
            "created_at": self.created_at,
            "estimated_token_budget": self.estimated_token_budget,
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, Any]) -> "ExecutionPlan":
        """Reconstruct plan from state dict (for coordinator to pick up mid-execution)."""
        steps = []
        for sd in d.get("steps", []):
            steps.append(PlanStep(
                step_id=sd["step_id"],
                capability=sd["capability"],
                display_name=sd.get("display_name", sd["capability"]),
                depends_on_steps=sd.get("depends_on_steps", []),
                can_run_parallel=sd.get("can_run_parallel", False),
                stage=sd.get("stage", 10),
                priority=sd.get("priority", "MEDIUM"),
                plan_key=sd.get("plan_key", sd["capability"]),
                node_name=sd.get("node_name", ""),
                context_hint=sd.get("context_hint", ""),
                status=sd.get("status", "pending"),
                retry_count=sd.get("retry_count", 0),
            ))
        return cls(
            plan_id=d.get("plan_id", str(uuid.uuid4())[:8]),
            category=d.get("category", ""),
            scope_status=d.get("scope_status", "IN_SCOPE"),
            steps=steps,
            rationale=d.get("rationale", ""),
            estimated_token_budget=d.get("estimated_token_budget", 10000),
            created_at=d.get("created_at", time.time()),
        )


# =============================================================================
# TOKEN BUDGET ESTIMATION
# =============================================================================

# Rough token budget per capability (intake + expert combined)
_TOKEN_ESTIMATES: dict[str, int] = {
    "business_analysis":   1200,
    "support_analysis":    1000,
    "technical_analysis":  1500,
    "architecture_analysis": 1800,
    "security_analysis":   1400,
    "performance_analysis": 1200,
    "compliance_analysis": 1000,
    "evidence_collection": 1000,
    "root_cause_analysis": 1200,
    "global_review":        800,
    "report_generation":   1500,
}

def _estimate_tokens(capability_names: list[str]) -> int:
    return sum(_TOKEN_ESTIMATES.get(c, 1000) for c in capability_names)


# =============================================================================
# RULE-BASED PLANNER — primary path (zero LLM)
# =============================================================================

def _rule_based_plan(
    category:        str,
    scope_status:    str,
    known_objects:   list[str],
    unknown_objects: list[str],
    confidence:      float,
) -> tuple[list[PlanStep], str, int]:
    """
    Build an ordered plan from the capability registry using dependency rules.
    Returns (steps, rationale, estimated_token_budget).
    """
    if scope_status == "OUT_OF_SCOPE":
        return [], "Scope OUT_OF_SCOPE — escalate to human immediately", 0

    exec_steps = build_execution_steps(category, scope_status)
    plan_steps = [PlanStep.from_execution_step(es) for es in exec_steps]

    # Drop capabilities with no registered implementation — log warning
    missing_impl = []
    for step in plan_steps:
        if not step.node_name:
            missing_impl.append(step.capability)
            step.status = "skipped"
            logger.warning(
                "No implementation registered for capability '%s' — step will be skipped",
                step.capability,
            )

    # Adaptive: if low confidence + unknown objects → add more evidence steps if present
    has_unknowns = bool(unknown_objects)
    low_confidence = confidence < 0.5
    if has_unknowns and low_confidence:
        for step in plan_steps:
            if step.capability == "evidence_collection":
                step.context_hint += " [PRIORITY-BOOST: unknown objects present, low confidence]"
                step.priority = "HIGH"

    capability_names = [s.capability for s in plan_steps if s.status != "skipped"]
    token_budget = _estimate_tokens(capability_names)

    rationale_parts = [
        f"Category: {category}, Scope: {scope_status}",
        f"Known objects: {len(known_objects)}, Unknown: {len(unknown_objects)}, Confidence: {confidence:.2f}",
        f"Steps: {', '.join(s.display_name for s in plan_steps if s.status != 'skipped')}",
    ]
    if missing_impl:
        rationale_parts.append(f"Skipped (no impl): {', '.join(missing_impl)}")

    return plan_steps, " | ".join(rationale_parts), token_budget


# =============================================================================
# LLM-ADAPTIVE PLANNER — optional override for complex cases
# =============================================================================

def _llm_adaptive_plan(
    llm,
    category:         str,
    scope_status:     str,
    known_objects:    list[str],
    unknown_objects:  list[str],
    confidence:       float,
    knowledge_summary: str,
    base_steps:       list[PlanStep],
) -> tuple[list[PlanStep], str]:
    """
    Ask LLM to review the rule-based plan and suggest adjustments.
    Returns (adjusted_steps, rationale).
    Only used when confidence < 0.4 or unknown_objects > 5.
    """
    from langchain_core.messages import HumanMessage, SystemMessage
    import json as _json

    available_caps = list(CAPABILITY_REGISTRY.keys())
    base_plan_text = "\n".join(
        f"  {s.step_id}: {s.display_name} (stage={s.stage}, parallel={s.can_run_parallel})"
        for s in base_steps
    )

    system = (
        "You are an Investigation Planner. Given an email investigation context, "
        "review a rule-based execution plan and suggest adjustments. "
        "Output valid JSON only."
    )
    user = f"""Investigation context:
- Category: {category}
- Scope: {scope_status}
- Known objects: {known_objects[:10]}
- Unknown objects: {unknown_objects[:10]}
- Confidence: {confidence:.2f}
- Knowledge summary (first 500 chars): {knowledge_summary[:500]}

Rule-based plan:
{base_plan_text}

Available capabilities: {available_caps}

Suggest a JSON adjustment:
{{
  "skip_capabilities": ["<cap_name>", ...],
  "add_optional_capabilities": ["<cap_name>", ...],
  "rationale": "<one sentence why>"
}}

Only skip or add capabilities from the available list. Output JSON only."""

    try:
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        raw  = resp.content if hasattr(resp, "content") else str(resp)
        import re
        m = re.search(r"\{[\s\S]*\}", raw)
        data = _json.loads(m.group(0)) if m else {}
    except Exception as exc:
        logger.warning("LLM plan adjustment failed: %s", exc)
        return base_steps, "LLM adjustment failed — using rule-based plan"

    skip_set = set(data.get("skip_capabilities", []))
    add_set  = set(data.get("add_optional_capabilities", []))
    adjusted = []

    for step in base_steps:
        if step.capability in skip_set:
            step.status = "skipped"
        adjusted.append(step)

    # Add optional capabilities suggested by LLM
    existing_caps = {s.capability for s in adjusted}
    extra_exec = build_execution_steps(category, scope_status, required_only=False)
    for es in extra_exec:
        if es.capability in add_set and es.capability not in existing_caps:
            extra_step = PlanStep.from_execution_step(es)
            if not extra_step.node_name:
                extra_step.status = "skipped"
            adjusted.append(extra_step)

    rationale = data.get("rationale", "LLM-adjusted plan")
    return adjusted, rationale


# =============================================================================
# PUBLIC API
# =============================================================================

def plan_investigation(
    email_category:   str,
    scope_status:     str          = "IN_SCOPE",
    known_objects:    list[str]    = (),
    unknown_objects:  list[str]    = (),
    confidence:       float        = 0.7,
    knowledge_package: dict        = (),
    llm                            = None,
    use_llm_adaptation: bool       = False,
) -> ExecutionPlan:
    """
    Primary API: build an ExecutionPlan for an investigation.

    Args:
        email_category:    classified category of the email
        scope_status:      "IN_SCOPE" | "PARTIAL" | "OUT_OF_SCOPE"
        known_objects:     entities found in KB
        unknown_objects:   entities NOT found in KB
        confidence:        overall classification confidence 0.0-1.0
        knowledge_package: coordinator_context dict (used by LLM adaptive path)
        llm:               LLM instance (required when use_llm_adaptation=True)
        use_llm_adaptation: use LLM to review and adjust the rule-based plan

    Returns:
        ExecutionPlan ready for serialization into investigation_plan state field.
    """
    known_objects   = list(known_objects or [])
    unknown_objects = list(unknown_objects or [])

    steps, rationale, token_budget = _rule_based_plan(
        category=email_category,
        scope_status=scope_status,
        known_objects=known_objects,
        unknown_objects=unknown_objects,
        confidence=confidence,
    )

    # LLM adaptation for low-confidence or ambiguous cases
    should_use_llm = (
        use_llm_adaptation
        and llm is not None
        and steps
        and (confidence < 0.4 or len(unknown_objects) > 5)
    )
    if should_use_llm:
        kp = knowledge_package or {}
        knowledge_summary = kp.get("business_context", "")[:300]
        steps, rationale = _llm_adaptive_plan(
            llm=llm,
            category=email_category,
            scope_status=scope_status,
            known_objects=known_objects,
            unknown_objects=unknown_objects,
            confidence=confidence,
            knowledge_summary=knowledge_summary,
            base_steps=steps,
        )
        capability_names = [s.capability for s in steps if s.status != "skipped"]
        token_budget = _estimate_tokens(capability_names)

    plan = ExecutionPlan(
        plan_id=str(uuid.uuid4())[:8].upper(),
        category=email_category,
        scope_status=scope_status,
        steps=steps,
        rationale=rationale,
        estimated_token_budget=token_budget,
    )

    logger.info(
        "Plan %s: %d steps for '%s' (scope=%s, confidence=%.2f)",
        plan.plan_id,
        sum(1 for s in steps if s.status != "skipped"),
        email_category,
        scope_status,
        confidence,
    )
    return plan


def advance_plan(
    plan_dict:    dict[str, Any],
    completed_id: Optional[str] = None,
    skipped_id:   Optional[str] = None,
    retry_id:     Optional[str] = None,
) -> dict[str, Any]:
    """
    Convenience: update an in-state plan_dict (from InvestigationState.investigation_plan)
    by marking one step done/skipped/retrying and returning the updated dict.

    Used by coordinator dispatch phase to update state without reconstructing full plan.
    """
    plan = ExecutionPlan.from_state_dict(plan_dict)
    if completed_id:
        plan.mark_completed(completed_id)
    if skipped_id:
        plan.mark_skipped(skipped_id)
    if retry_id:
        plan.mark_retrying(retry_id)
    return plan.to_state_dict()


def next_node_from_plan(plan_dict: dict[str, Any]) -> Optional[str]:
    """
    Given a serialized plan dict, return the LangGraph node_name of the next step.
    Returns None when the plan is complete.
    Returns "Human_Review" when scope is OUT_OF_SCOPE.
    """
    plan = ExecutionPlan.from_state_dict(plan_dict)
    if plan.scope_status == "OUT_OF_SCOPE":
        return "Human_Review"

    completed = [s.step_id for s in plan.steps if s.status == "completed"]
    skipped   = [s.step_id for s in plan.steps if s.status == "skipped"]
    nxt = plan.next_step(completed, skipped)
    if not nxt:
        return None
    return nxt.node_name or None
