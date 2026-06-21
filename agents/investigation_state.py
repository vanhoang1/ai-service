"""
agents/investigation_state.py — InvestigationState TypedDict (Single Source of Truth).

Architecture contract:
  - All agents communicate EXCLUSIVELY through structured state fields.
  - No agent reads another agent's free-text output.
  - Coordinator is the ONLY component that merges agent outputs into state.
  - email_category is a WORKFLOW ROUTING LABEL — never a feature or module name.
"""

from __future__ import annotations

from typing import Any, Optional, TypedDict


# ── Structured sub-types ──────────────────────────────────────────────────────

class VerifiedFact(TypedDict, total=False):
    """A confirmed fact produced by an analyst and verified by coordinator."""
    fact:            str
    source:          str    # "business_analyst" | "technical_analyst" | "support_analyst"
    confidence:      float  # 0.0–1.0
    supporting_refs: list[str]


class Evidence(TypedDict, total=False):
    """A piece of structured evidence collected by Evidence_Collector."""
    id:          str
    description: str
    source:      str    # originating analyst
    confidence:  float  # 0.0–1.0
    type:        str    # "verified" | "weak"


class RootCause(TypedDict, total=False):
    """A candidate or coordinator-verified root cause."""
    id:                  str
    cause:               str
    confidence:          float
    supporting_evidence: list[str]   # Evidence IDs
    fix_suggestion:      str
    priority:            str   # "immediate" | "high" | "medium" | "low"
    category:            str   # "code_bug" | "design_flaw" | "configuration" | "external" | "process"
    verified:            bool  # set True only by coordinator


class Question(TypedDict, total=False):
    """A structured question for the human reviewer."""
    id:       str
    question: str
    context:  str
    urgency:  str   # "high" | "medium" | "low"


class Recommendation(TypedDict, total=False):
    """A business or technical recommendation."""
    priority:    str   # "high" | "medium" | "low"
    action:      str
    rationale:   str
    responsible: str


class ConfidenceResult(TypedDict, total=False):
    """Per-dimension confidence tracking, updated incrementally by coordinator."""
    overall:   float
    business:  float
    technical: float
    evidence:  float


# ── Main state ────────────────────────────────────────────────────────────────

class InvestigationState(TypedDict, total=False):

    # ── Email Input ───────────────────────────────────────────────────────────
    raw_email:     str
    email_subject: str
    email_sender:  str
    email_body:    str
    payload:       dict[str, Any]

    # ── Email Classification ──────────────────────────────────────────────────
    # IMPORTANT: email_category is a WORKFLOW ROUTING LABEL ONLY.
    # Allowed values: "bug_report" | "feature_request" | "support_request" |
    #                 "architecture_review" | "investigation_request" | "general_question"
    # It MUST NEVER appear as a business feature name, module name, or domain name.
    email_category:            str
    classification_confidence: float
    classification_reasoning:  str

    # ── Investigation Identity ────────────────────────────────────────────────
    investigation_id:     str
    investigation_status: str   # "in_progress" | "completed" | "escalated"
    priority:             str   # "low" | "medium" | "high" | "critical"
    repository_scope:     str

    # ── Structured Business Facts ─────────────────────────────────────────────
    # Set by coordinator AFTER merging Business Analyst structured output.
    # These values are EXTRACTED from email content, NEVER inferred from email_category.
    business_domain:    str            # e.g. "Order Management", "Inventory", "Payment"
    business_process:   list[str]      # e.g. ["Order Tracking", "Barcode Scanning"]
    affected_feature:   Optional[str]  # real feature from email body, or None if unknown
    business_findings:  list[dict]     # [{area, finding, severity, impact}]
    business_risks:     list[dict]     # [{risk, impact, probability}]
    business_confidence: float

    # ── Knowledge Boundary ────────────────────────────────────────────────────
    known_components:        list[str]  # entities confirmed present in KB
    unknown_components:      list[str]  # mentioned but NOT found in KB
    architecture_components: list[str]  # architecture-layer components from technical KB
    affected_modules:        list[str]  # confirmed modules (coordinator-verified)
    candidate_modules:       list[str]  # from Technical Analyst (unverified)
    candidate_files:         list[str]  # source files suggested by Technical Analyst
    candidate_functions:     list[str]  # functions/methods suggested by Technical Analyst
    technical_risks:         list[dict] # [{risk, severity, description}] from Technical Analyst
    technical_confidence:    float
    scope_status:            str        # "IN_SCOPE" | "PARTIAL" | "OUT_OF_SCOPE"
    boundary_reason:         str

    # ── Knowledge Retrieval Orchestrator (Phase 4) ───────────────────────────
    # knowledge_package is the authoritative KnowledgePackage returned by
    # execute_retrieval_plan(). coordinator_context is set equal to it for
    # backward compatibility — agents always read coordinator_context.
    knowledge_package:  dict[str, Any]   # full KnowledgePackage from KnowledgeRetrievalOrchestrator
    retrieval_plan:     dict[str, Any]   # RetrievalPlan used to build knowledge_package
    retrieval_trace:    list[dict[str, Any]]  # one entry per KB query (audit log)

    # ── Coordinator KB Context (read-only for agents) ─────────────────────────
    coordinator_context: dict[str, Any]   # = knowledge_package (superset of old format)

    # ── Structured Evidence ───────────────────────────────────────────────────
    verified_facts:  list[VerifiedFact]   # facts from all analysts, merged by coordinator
    weak_evidence:   list[dict]           # low-confidence evidence from Evidence_Collector
    evidence:        list[Evidence]       # collected by Evidence_Collector (verified + weak)
    evidence_score:  float                # overall evidence quality 0.0-1.0
    missing_evidence: list[dict[str, str]]  # [{description, source}]

    # ── Root Cause Analysis ───────────────────────────────────────────────────
    candidate_root_causes:  list[RootCause]  # from Root_Cause_Analyzer (unverified)
    verified_root_causes:   list[RootCause]  # coordinator-verified subset
    supported_evidence:     list[str]        # evidence IDs backing verified root causes
    unsupported_hypothesis: list[str]        # root cause text that couldn't be substantiated

    # ── Human Interaction ─────────────────────────────────────────────────────
    questions_to_human: list[Question]   # structured, merged by coordinator from all agents
    human_questions:    list[str]        # flat list (for Human_Review node and backward compat)

    # ── Recommendations ───────────────────────────────────────────────────────
    recommendations: list[Recommendation]

    # ── Confidence ────────────────────────────────────────────────────────────
    confidence: ConfidenceResult

    # ── Review Results ────────────────────────────────────────────────────────
    review_score:           int
    review_notes:           str
    review_hallucinations:  list[str]  # specific hallucinations detected by Global_Reviewer
    review_missing:         list[str]  # sections/info missing from report (backward compat)
    review_missing_info:    list[str]  # renamed: missing_information from GlobalReviewer contract
    review_conflicts:       list[str]  # internal contradictions
    review_quality_issues:  list[str]  # writing/structural quality issues
    review_retry_target:    str        # agent coordinator should retry (from Global_Reviewer)

    # ── Hub-and-Spoke Coordinator ─────────────────────────────────────────────
    coordinator_context:        dict[str, Any]
    coordinator_iteration:      int
    coordinator_validation_log: list[dict[str, Any]]
    coordinator_feedback:       str

    coordinator_phase:  str             # "planning" | "dispatching" | "done"
    investigation_plan: dict[str, Any]  # {pending, completed, skipped, retrying, current, stage}
    dispatch_history:   list[dict[str, Any]]
    next_action:        str             # routing signal — set only by coordinator
    synthesis:          dict[str, Any]  # {quality_by_agent, unknown_claims, overall_confidence}

    # ── Backward-Compatible Fields ────────────────────────────────────────────
    # Kept for reporter / human_review / tests.  Populated by coordinator from
    # structured fields above when needed.
    known_objects:         list[str]         # = known_components (coordinator alias)
    unknown_objects:       list[str]         # = unknown_components (coordinator alias)
    evidence_list:         list[dict[str, Any]]  # = evidence (flat format for backward compat)
    evidence_count:        int
    evidence_confidence:   float
    root_cause_confidence: float
    impact_analysis:       dict[str, Any]
    validation_decision:   str               # "NEEDS_HUMAN" | "RERUN_AGENT" | "APPROVED"
    rerun_target:          str
    agent_schedule:        dict[str, bool]

    # ── Backward-Compatible Agent Output Bags ────────────────────────────────
    # Coordinator writes to these after merging so nodes that read them keep working.
    # Direct agent-to-agent reading is FORBIDDEN — always go through coordinator.
    business_analyst_output:  dict[str, Any]
    support_analyst_output:   dict[str, Any]
    technical_analyst_output: dict[str, Any]

    # ── Final Output ──────────────────────────────────────────────────────────
    final_report:         str
    email_draft:          str
    escalation_reason:    str
    human_review_package: dict[str, Any]

    # ── Evaluation Framework (Phase 5) ────────────────────────────────────────
    # Set by the Evaluator node (post-investigation, read-only for all other nodes).
    evaluation_id:    str       # e.g. "EVAL-1A2B3C4D"
    evaluation_score: float     # overall quality score 0.0–1.0
    evaluation_grade: str       # "A" | "B" | "C" | "D" | "F"
    evaluation_alerts: list[dict[str, Any]]  # alerts fired during evaluation

    # ── Cross-Cutting ─────────────────────────────────────────────────────────
    investigation_logs: list[str]
    execution_times:    dict[str, float]
    metadata:           dict[str, Any]
