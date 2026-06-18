"""
agents/investigation_state.py — InvestigationState TypedDict.

Central mutable state cho Multi-Agent Investigation Platform.
Tất cả field đều optional (total=False) — mỗi node chỉ update phần của mình.
LangGraph merge các dict return từ node vào state tập trung.
"""

from __future__ import annotations

from typing import Any, TypedDict


class InvestigationState(TypedDict, total=False):

    # ── Email Input ───────────────────────────────────────────────────────────
    raw_email:      str
    email_subject:  str
    email_sender:   str
    email_body:     str
    payload:        dict[str, Any]

    # ── Email Classification ──────────────────────────────────────────────────
    # category: feature_request | support_request | bug_report |
    #            architecture_review | investigation_request | general_question
    email_category:            str
    classification_confidence: float   # 0.0 – 1.0
    classification_reasoning:  str

    # ── Investigation Plan ────────────────────────────────────────────────────
    investigation_id:      str          # INV-XXXXXXXX
    objectives:            list[str]
    areas_to_investigate:  list[str]
    analysts_required:     list[str]    # ["business","feature","support","technical"]
    estimated_risk:        str          # low | medium | high | critical

    # ── Analyst Outputs ───────────────────────────────────────────────────────
    business_analyst_output:   dict[str, Any]   # findings, risks, recommendations, confidence
    feature_analyst_output:    dict[str, Any]   # scope, modules, api_changes, design_proposal
    support_analyst_output:    dict[str, Any]   # issue, steps, severity, workaround
    technical_analyst_output:  dict[str, Any]   # code_impact, arch_impact, perf, security

    # ── Aggregated Evidence ───────────────────────────────────────────────────
    # Each item: {source, description, confidence, analyst}
    evidence_list:       list[dict[str, Any]]
    evidence_count:      int
    evidence_confidence: float                  # weighted average confidence

    # ── Hypotheses ────────────────────────────────────────────────────────────
    # Each item: {hypothesis, probability, evidence: [str], risk_if_true}
    # Minimum 3 required — Hypothesis_Generator enforces this
    hypotheses:  list[dict[str, Any]]

    # ── Suspicion Expansion ───────────────────────────────────────────────────
    # Each suspicious_area: {area, risk_level, description, dependencies, downstream, upstream}
    suspicious_areas:  list[dict[str, Any]]
    risk_map:          dict[str, Any]   # module → risk_score + affected_by
    dependency_graph:  dict[str, Any]   # module → {depends_on: [], depended_by: []}

    # ── Root Cause Analysis ───────────────────────────────────────────────────
    # Each root_cause: {cause, confidence, evidence: [str], fix_suggestion, priority}
    root_causes:            list[dict[str, Any]]
    root_cause_confidence:  float
    affected_modules:       list[str]
    impact_analysis:        dict[str, Any]   # {user_impact, business_impact, technical_impact}

    # ── Global Review Loop ────────────────────────────────────────────────────
    review_score:                  int    # 0 – 100
    review_approved:               bool
    review_missing_sections:       list[str]
    review_issues:                 list[str]
    review_hallucination_detected: bool
    review_confidence:             float  # reviewer confidence in the analysis
    revision_feedback:             str    # detailed instructions for Revision_Analyst
    retry_count:                   int    # 0-based; incremented by Revision_Analyst

    # ── Escalation ────────────────────────────────────────────────────────────
    escalation_reason:    str
    human_review_package: dict[str, Any]   # structured package for human reviewer

    # ── Final Output ──────────────────────────────────────────────────────────
    final_report:  str
    email_draft:   str

    # ── Cross-Cutting Concerns ────────────────────────────────────────────────
    investigation_logs:  list[str]
    execution_times:     dict[str, float]   # node_name → elapsed_seconds
    metadata:            dict[str, Any]
