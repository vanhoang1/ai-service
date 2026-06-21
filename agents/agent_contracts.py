"""
agents/agent_contracts.py — Per-agent output validation contracts.

Architecture contract:
  Each agent is a microservice with a strict input/output domain.
  Agents ONLY return their output bag. Coordinator merges everything.

  validate_agent_contract(plan_key, output) → (is_valid, violations)
  strip_to_contract(plan_key, output) → cleaned output (removes out-of-scope keys)

Rules enforced:
  - Business Analyst  : only business domain, process, findings, risks, confidence
  - Support Analyst   : only issue, reproduction, severity, workaround, questions
  - Technical Analyst : only candidate modules/files/functions, technical findings/risks
  - Evidence Collector: only verified_facts, weak_evidence, missing_evidence, evidence_score
  - Root Cause Analyzer: only candidate_root_causes, supported_evidence, unsupported_hypothesis, confidence
  - Global Reviewer   : only score, hallucinations, conflicts, missing_information, quality_issues, retry_target
"""

from __future__ import annotations
from typing import Any

# ── Per-agent ALLOWED fields (whitelist) ─────────────────────────────────────

_ALLOWED: dict[str, frozenset[str]] = {
    "business_analyst": frozenset({
        "business_domain",
        "business_process",
        "affected_feature",
        "business_findings",   # list[{area, finding, severity, impact}]
        "business_risks",      # list[{risk, impact, probability}]
        "business_confidence", # float
        "known_modules",
        "unknown_modules",
        "questions",           # list[{id, question, context, urgency}]
    }),

    "support_analyst": frozenset({
        "issue_description",
        "reproduction_steps",
        "severity",
        "affected_users",
        "workaround",
        "error_messages",
        "questions",           # list[{id, question, context, urgency}]
        "confidence",
    }),

    "technical_analyst": frozenset({
        "candidate_modules",   # list[str] — modules confirmed in KB
        "candidate_files",     # list[str] — source files
        "candidate_functions", # list[str] — functions/methods
        "technical_findings",  # list[{area, finding, severity, evidence}]
        "technical_risks",     # list[{risk, severity, description}]
        "technical_confidence",# float
    }),

    "evidence_collector": frozenset({
        "verified_facts",    # list[{id, description, source, confidence}]
        "weak_evidence",     # list[{id, description, source, confidence}]
        "missing_evidence",  # list[{description, source}]
        "evidence_score",    # float
    }),

    "root_cause_analyzer": frozenset({
        "candidate_root_causes",   # list[{id, cause, confidence, ...}]
        "supported_evidence",      # list[str] — evidence IDs that back candidates
        "unsupported_hypothesis",  # list[str] — causes that couldn't be substantiated
        "root_cause_confidence",   # float
    }),

    "global_reviewer": frozenset({
        "score",               # int 0-100
        "hallucinations",      # list[str]
        "conflicts",           # list[str]
        "missing_information", # list[str]
        "quality_issues",      # list[str] — writing/structural quality
        "retry_target",        # str | null — agent to retry
    }),
}

# ── Per-agent FORBIDDEN fields (blacklist — belt-and-suspenders) ─────────────

_FORBIDDEN: dict[str, frozenset[str]] = {
    "business_analyst": frozenset({
        # Technical domain
        "candidate_modules", "candidate_files", "candidate_functions",
        "technical_findings", "technical_risks", "technical_confidence",
        "architecture_impact", "code_impact", "arch_impact",
        "security_impact", "perf_impact",
        # Root cause domain
        "candidate_root_causes", "verified_root_causes", "root_cause_confidence",
        "fix_suggestion", "affected_modules",
        # Evidence domain
        "evidence", "evidence_list", "verified_facts", "weak_evidence",
        # Routing signals — never in output
        "email_category", "next_action", "coordinator_phase",
    }),

    "support_analyst": frozenset({
        # Business domain (coordinator already merged these)
        "business_domain", "business_process", "business_findings",
        "business_risks", "business_confidence",
        # Technical domain
        "candidate_modules", "candidate_files", "candidate_functions",
        "technical_findings", "technical_risks", "technical_confidence",
        # Root cause / evidence
        "candidate_root_causes", "fix_suggestion", "evidence",
        "verified_facts", "weak_evidence",
        # Routing signals
        "email_category", "next_action",
    }),

    "technical_analyst": frozenset({
        # Business domain (read-only inputs — must not be rewritten)
        "business_domain", "business_process", "business_findings",
        "business_risks", "business_confidence",
        # Routing / workflow signals
        "email_category", "workflow_category", "next_action",
        # Evidence / root cause domain
        "verified_facts", "weak_evidence", "candidate_root_causes",
        "root_cause_confidence",
        # Human-facing outputs
        "recommendations", "human_questions", "questions_to_human",
        # Support domain
        "issue_description", "reproduction_steps", "workaround",
    }),

    "evidence_collector": frozenset({
        # Root cause domain — EC must not generate root causes
        "candidate_root_causes", "verified_root_causes",
        "root_cause_confidence", "fix_suggestion",
        "impact_analysis",
        # Business domain
        "business_domain", "business_process", "business_findings",
        "business_risks", "business_confidence",
        # Technical domain
        "candidate_modules", "candidate_files", "candidate_functions",
        "technical_findings", "architecture_impact",
        # Routing signals
        "email_category", "next_action",
    }),

    "root_cause_analyzer": frozenset({
        # Human interaction — Coordinator only
        "questions", "recommendations", "human_questions", "questions_to_human",
        "email_draft", "final_report",
        # Business domain
        "business_domain", "business_process", "business_findings", "business_risks",
        # Technical input fields (read-only)
        "candidate_modules", "candidate_files",
        # Evidence fields (read-only)
        "evidence", "verified_facts", "weak_evidence", "missing_evidence",
        # Routing signals
        "email_category", "next_action",
    }),

    "global_reviewer": frozenset({
        # Business domain
        "business_domain", "business_process", "business_findings", "business_risks",
        "business_confidence",
        # Technical domain
        "candidate_modules", "candidate_files", "candidate_functions",
        "technical_findings", "technical_risks", "technical_confidence",
        # Root cause domain (Reviewer must NOT generate root causes)
        "candidate_root_causes", "verified_root_causes",
        "root_cause_confidence", "fix_suggestion", "affected_modules",
        # Evidence domain
        "evidence", "verified_facts", "weak_evidence",
        # Human outputs
        "recommendations", "questions", "human_questions",
        # Routing signals
        "email_category", "next_action",
    }),
}


# ── Public API ────────────────────────────────────────────────────────────────

def validate_agent_contract(
    plan_key: str,
    output:   dict[str, Any],
) -> tuple[bool, list[str]]:
    """
    Validate agent output against its contract.

    Two checks (both run, violations from both reported):
      1. Forbidden check — any key in FORBIDDEN triggers a violation
      2. Whitelist check — any key NOT in ALLOWED triggers a violation

    Returns:
      (True, [])                   — output is compliant
      (False, ["violation", ...])  — violations list
    """
    violations: list[str] = []
    allowed   = _ALLOWED.get(plan_key)
    forbidden = _FORBIDDEN.get(plan_key, frozenset())

    for key in output:
        if key in forbidden:
            violations.append(f"forbidden field '{key}' in {plan_key} output")

    if allowed:
        for key in output:
            if key not in allowed:
                violations.append(f"out-of-contract field '{key}' in {plan_key} output")

    return len(violations) == 0, violations


def strip_to_contract(
    plan_key: str,
    output:   dict[str, Any],
) -> dict[str, Any]:
    """
    Return a copy of output with all out-of-contract keys removed.
    Used by coordinator to sanitize output before merging.
    """
    allowed   = _ALLOWED.get(plan_key)
    forbidden = _FORBIDDEN.get(plan_key, frozenset())

    result = {k: v for k, v in output.items() if k not in forbidden}
    if allowed:
        result = {k: v for k, v in result.items() if k in allowed}
    return result
