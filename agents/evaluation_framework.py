"""
agents/evaluation_framework.py — Investigation Evaluation Engine.

ARCHITECTURE CONTRACT:
  - Read-only: never modifies InvestigationState.
  - No LLM calls: all scoring is deterministic from state fields.
  - No I/O: pure functions — caller handles persistence.
  - Called ONLY by the Evaluator graph node (post-investigation).

Evaluation Dimensions (weights sum to 1.0):
  1. Business Quality      (0.15) — domain understanding, findings, confidence
  2. Technical Quality     (0.20) — module accuracy, hallucination rate, confidence
  3. Evidence Quality      (0.20) — coverage, verified ratio, completeness
  4. Root Cause Quality    (0.20) — verified RCs, confidence, traceability
  5. Human Interaction     (0.10) — question necessity, burden, redundancy
  6. Retrieval Quality     (0.10) — KB recall, precision, useful chunks
  7. Runtime Quality       (0.05) — latency, retries, parallelism

Output: EvaluationReport dict — stored by evaluation_store.py.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

# =============================================================================
# CONSTANTS
# =============================================================================

_DIM_WEIGHTS = {
    "business":          0.15,
    "technical":         0.20,
    "evidence":          0.20,
    "root_cause":        0.20,
    "human_interaction": 0.10,
    "retrieval":         0.10,
    "runtime":           0.05,
}

_GRADE_THRESHOLDS = [
    (0.85, "A"), (0.70, "B"), (0.55, "C"), (0.40, "D"), (0.0, "F"),
]

# Alert rules: (field_accessor, threshold, alert_type, message)
# Checked in order — first match wins per rule.
_ALERT_RULES: list[dict[str, Any]] = [
    {
        "id":      "hallucination_high",
        "check":   lambda r: r["hallucination_count"] > 5,
        "level":   "critical",
        "message": "Hallucination count > 5 — investigation reliability severely compromised",
    },
    {
        "id":      "hallucination_warning",
        "check":   lambda r: r["hallucination_count"] > 2,
        "level":   "warning",
        "message": "Hallucination count > 2 — review technical accuracy",
    },
    {
        "id":      "max_retries",
        "check":   lambda r: r["retry_count"] >= 2,
        "level":   "alert",
        "message": "Coordinator reached max retry limit — investigation quality degraded",
    },
    {
        "id":      "low_evidence",
        "check":   lambda r: r["dimension_scores"]["evidence"] < 0.45,
        "level":   "alert",
        "message": "Evidence coverage < 45% — root causes may be unsupported",
    },
    {
        "id":      "low_technical",
        "check":   lambda r: r["dimension_scores"]["technical"] < 0.45,
        "level":   "warning",
        "message": "Technical quality < 45% — module/file claims likely hallucinated",
    },
    {
        "id":      "poor_retrieval",
        "check":   lambda r: r["dimension_scores"]["retrieval"] < 0.40,
        "level":   "warning",
        "message": "Retrieval recall < 40% — KB may be missing coverage for this topic",
    },
    {
        "id":      "low_overall",
        "check":   lambda r: r["overall_score"] < 0.40,
        "level":   "alert",
        "message": "Overall quality < 40% — investigation output should not be used without human review",
    },
    {
        "id":      "high_human_burden",
        "check":   lambda r: r["questions_asked"] > 5,
        "level":   "warning",
        "message": "More than 5 questions asked — investigation scope may be out of KB coverage",
    },
    {
        "id":      "slow_investigation",
        "check":   lambda r: r["total_latency_ms"] > 120_000,
        "level":   "warning",
        "message": "Investigation took > 120s — check LLM latency and retry count",
    },
]


# =============================================================================
# DIMENSION SCORERS
# =============================================================================

def _score_business(state: dict) -> dict[str, Any]:
    """
    Scores business quality 0.0–1.0.
    Sub-dimensions: understanding (domain populated), impact (findings count/severity),
    confidence (from Business Analyst).
    """
    domain   = state.get("business_domain", "") or ""
    findings = state.get("business_findings") or []
    risks    = state.get("business_risks") or []
    conf     = float(state.get("business_confidence", 0.5))

    understanding = 0.9 if len(domain) >= 5 else (0.4 if domain else 0.1)

    sev_map  = {"high": 1.0, "critical": 1.0, "medium": 0.6, "low": 0.3}
    if findings:
        avg_sev = sum(sev_map.get(str(f.get("severity", "low")).lower(), 0.3) for f in findings) / len(findings)
        impact  = min(1.0, 0.3 + avg_sev * 0.5 + min(len(findings), 5) * 0.08)
    else:
        impact = 0.1

    has_risks = min(1.0, len(risks) * 0.25) if risks else 0.0

    score = understanding * 0.35 + impact * 0.40 + conf * 0.15 + has_risks * 0.10
    return {
        "score":         round(score, 3),
        "understanding": round(understanding, 3),
        "impact":        round(impact, 3),
        "confidence":    round(conf, 3),
        "findings_count": len(findings),
        "risks_count":   len(risks),
    }


def _score_technical(state: dict) -> dict[str, Any]:
    """
    Scores technical quality 0.0–1.0.
    Sub-dimensions: module accuracy (vs known_components), hallucination penalty,
    confidence, file coverage.
    """
    candidate_modules = state.get("candidate_modules") or []
    candidate_files   = state.get("candidate_files") or []
    known_comps       = set((state.get("known_components") or []))
    tech_conf         = float(state.get("technical_confidence", 0.5))
    hallucinations    = state.get("review_hallucinations") or []

    if candidate_modules:
        confirmed = sum(1 for m in candidate_modules if m in known_comps)
        module_accuracy = confirmed / len(candidate_modules)
    else:
        module_accuracy = 0.3  # neutral — no modules claimed

    file_score = min(1.0, len(candidate_files) * 0.15 + 0.1) if candidate_files else 0.1

    hal_penalty = max(0.0, 1.0 - len(hallucinations) * 0.25)

    score = (
        module_accuracy * 0.35
        + tech_conf     * 0.25
        + file_score    * 0.15
        + hal_penalty   * 0.25
    )
    return {
        "score":            round(score, 3),
        "module_accuracy":  round(module_accuracy, 3),
        "file_score":       round(file_score, 3),
        "confidence":       round(tech_conf, 3),
        "hallucination_penalty": round(hal_penalty, 3),
        "hallucination_count":   len(hallucinations),
        "candidate_modules":     len(candidate_modules),
        "candidate_files":       len(candidate_files),
    }


def _score_evidence(state: dict) -> dict[str, Any]:
    """
    Scores evidence quality 0.0–1.0.
    Sub-dimensions: evidence_score (from EC), verified ratio, completeness.
    """
    ev_score      = float(state.get("evidence_score", 0.5))
    verified_facts = state.get("verified_facts") or []
    weak_evidence  = state.get("weak_evidence") or []
    missing        = state.get("missing_evidence") or []
    evidence       = state.get("evidence") or []

    total_ev = len(verified_facts) + len(weak_evidence) or len(evidence)
    if total_ev > 0:
        verified_ratio = len(verified_facts) / max(total_ev, 1)
    else:
        verified_ratio = 0.0

    has_any = 1.0 if total_ev > 0 else 0.0
    completeness = max(0.0, 1.0 - len(missing) * 0.12)

    score = (
        ev_score       * 0.40
        + verified_ratio * 0.25
        + has_any        * 0.20
        + completeness   * 0.15
    )
    return {
        "score":           round(score, 3),
        "evidence_score":  round(ev_score, 3),
        "verified_ratio":  round(verified_ratio, 3),
        "completeness":    round(completeness, 3),
        "verified_count":  len(verified_facts),
        "weak_count":      len(weak_evidence),
        "missing_count":   len(missing),
    }


def _score_root_cause(state: dict) -> dict[str, Any]:
    """
    Scores root cause quality 0.0–1.0.
    Sub-dimensions: verified RCs present, confidence, support ratio, traceability.
    """
    verified_rcs  = state.get("verified_root_causes") or []
    candidate_rcs = state.get("candidate_root_causes") or []
    rc_confidence = float(state.get("root_cause_confidence", 0.5))

    has_verified = 1.0 if verified_rcs else 0.2

    all_rcs = verified_rcs or candidate_rcs
    if all_rcs:
        supported = sum(1 for rc in all_rcs if rc.get("supporting_evidence"))
        support_ratio = supported / len(all_rcs)
        has_trace = all(rc.get("supporting_evidence") for rc in all_rcs)
        traceability = 1.0 if has_trace else 0.5
    else:
        support_ratio = 0.0
        traceability  = 0.0

    score = (
        has_verified   * 0.40
        + rc_confidence  * 0.25
        + support_ratio  * 0.20
        + traceability   * 0.15
    )
    return {
        "score":            round(score, 3),
        "has_verified":     len(verified_rcs) > 0,
        "verified_count":   len(verified_rcs),
        "candidate_count":  len(candidate_rcs),
        "confidence":       round(rc_confidence, 3),
        "support_ratio":    round(support_ratio, 3),
        "traceability":     round(traceability, 3),
    }


def _score_human_interaction(state: dict) -> dict[str, Any]:
    """
    Scores human interaction quality 0.0–1.0.
    Fewer questions = better when APPROVED. Questions are expected when NEEDS_HUMAN.
    """
    outcome    = state.get("validation_decision", "APPROVED")
    human_qs   = state.get("human_questions") or []
    q_count    = len(human_qs)
    scope      = state.get("scope_status", "IN_SCOPE")

    if outcome == "APPROVED":
        # APPROVED: best when no questions needed
        question_quality = max(0.0, 1.0 - q_count * 0.15)
        necessity        = 1.0 if q_count == 0 else max(0.5, 1.0 - q_count * 0.1)
    else:
        # NEEDS_HUMAN or OUT_OF_SCOPE: questions are expected/necessary
        question_quality = min(1.0, q_count / 3.0) if q_count > 0 else 0.2
        necessity        = 1.0  # asking questions is the right thing here

    redundancy_penalty = max(0.0, 1.0 - max(0, q_count - 5) * 0.2)

    score = question_quality * 0.50 + necessity * 0.30 + redundancy_penalty * 0.20
    return {
        "score":            round(score, 3),
        "question_quality": round(question_quality, 3),
        "necessity":        round(necessity, 3),
        "redundancy_score": round(redundancy_penalty, 3),
        "questions_count":  q_count,
        "outcome":          outcome,
    }


def _score_retrieval(state: dict) -> dict[str, Any]:
    """
    Scores retrieval quality 0.0–1.0 from retrieval_trace.
    Sub-dimensions: recall (queries with results), precision (avg similarity), useful ratio.
    """
    traces = state.get("retrieval_trace") or []

    if not traces:
        return {
            "score": 0.5,  # neutral — no trace data
            "recall": 0.5, "precision": 0.5, "useful_ratio": 0.5,
            "total_queries": 0, "missing_queries": 0, "avg_score": 0.5,
        }

    total     = len(traces)
    missing   = sum(1 for t in traces if t.get("missing", True))
    has_results = total - missing
    recall    = has_results / total

    scores    = [t.get("avg_score", 0.0) for t in traces if not t.get("missing")]
    precision = sum(scores) / len(scores) if scores else 0.0

    useful    = sum(1 for t in traces if t.get("results_count", 0) >= 2)
    useful_ratio = useful / total

    score = recall * 0.40 + precision * 0.35 + useful_ratio * 0.25
    return {
        "score":          round(score, 3),
        "recall":         round(recall, 3),
        "precision":      round(precision, 3),
        "useful_ratio":   round(useful_ratio, 3),
        "total_queries":  total,
        "missing_queries": missing,
        "avg_score":      round(precision, 3),
    }


def _score_runtime(state: dict) -> dict[str, Any]:
    """
    Scores runtime quality 0.0–1.0.
    Sub-dimensions: latency (target < 60s), retry count, coordinator iterations.
    """
    times     = state.get("execution_times") or {}
    # execution_times are in seconds (node elapsed time)
    total_ms  = sum(float(v) for v in times.values()) * 1000  # s → ms

    latency_score = max(0.0, 1.0 - total_ms / 120_000)  # full score if < 120s
    retry_count   = state.get("coordinator_iteration", 0) or 0
    retry_score   = max(0.0, 1.0 - retry_count * 0.25)

    score = latency_score * 0.65 + retry_score * 0.35
    return {
        "score":         round(score, 3),
        "latency_score": round(latency_score, 3),
        "retry_score":   round(retry_score, 3),
        "total_ms":      round(total_ms, 1),
        "retry_count":   retry_count,
        "node_times":    {k: round(float(v), 3) for k, v in times.items()},
    }


# =============================================================================
# AGENT SCORECARD
# =============================================================================

def _build_agent_scorecard(state: dict) -> dict[str, Any]:
    """
    Build per-agent scorecard from state fields.
    Each agent: accuracy, hallucination_rate, retry_count, avg_confidence, latency_ms.
    """
    plan       = state.get("investigation_plan") or {}
    retrying   = plan.get("retrying") or {}
    times      = state.get("execution_times") or {}
    known_comp = set(state.get("known_components") or [])

    scorecard: dict[str, Any] = {}

    # Business Analyst
    biz_out = state.get("business_analyst_output") or {}
    if biz_out:
        known_mods = biz_out.get("known_modules", []) or []
        unk_mods   = biz_out.get("unknown_modules", []) or []
        total      = len(known_mods) + len(unk_mods)
        accuracy   = len(known_mods) / total if total > 0 else 0.5
        scorecard["business_analyst"] = {
            "accuracy":          round(accuracy, 3),
            "hallucination_rate": 0.0,  # anti-hallucination enforced structurally
            "retry_count":        retrying.get("business_analyst", 0),
            "avg_confidence":     round(float(biz_out.get("business_confidence", 0.5)), 3),
            "latency_ms":         round(float(times.get("Business_Analyst", 0)) * 1000, 1),
        }

    # Support Analyst
    sup_out = state.get("support_analyst_output") or {}
    if sup_out:
        scorecard["support_analyst"] = {
            "accuracy":           round(float(sup_out.get("confidence", 0.5)), 3),
            "hallucination_rate": 0.0,
            "retry_count":        retrying.get("support_analyst", 0),
            "avg_confidence":     round(float(sup_out.get("confidence", 0.5)), 3),
            "latency_ms":         round(float(times.get("Support_Analyst", 0)) * 1000, 1),
        }

    # Technical Analyst
    ta_out = state.get("technical_analyst_output") or {}
    if ta_out:
        cand_mods  = ta_out.get("candidate_modules", []) or []
        confirmed  = sum(1 for m in cand_mods if m in known_comp)
        accuracy   = confirmed / len(cand_mods) if cand_mods else 0.5
        hallucinations = state.get("review_hallucinations") or []
        hal_rate   = min(1.0, len(hallucinations) / max(len(cand_mods), 1))
        scorecard["technical_analyst"] = {
            "accuracy":           round(accuracy, 3),
            "hallucination_rate": round(hal_rate, 3),
            "retry_count":        retrying.get("technical_analyst", 0),
            "avg_confidence":     round(float(ta_out.get("technical_confidence", 0.5)), 3),
            "latency_ms":         round(float(times.get("Technical_Analyst", 0)) * 1000, 1),
        }

    # Evidence Collector
    ec_out = state.get("evidence_collector_output") or {}
    if ec_out:
        scorecard["evidence_collector"] = {
            "accuracy":           round(float(ec_out.get("evidence_score", 0.5)), 3),
            "hallucination_rate": 0.0,
            "retry_count":        retrying.get("evidence_collector", 0),
            "avg_confidence":     round(float(ec_out.get("evidence_score", 0.5)), 3),
            "latency_ms":         round(float(times.get("Evidence_Collector", 0)) * 1000, 1),
        }

    # Root Cause Analyzer
    rca_out = state.get("root_cause_analyzer_output") or {}
    if rca_out:
        scorecard["root_cause_analyzer"] = {
            "accuracy":           round(float(rca_out.get("root_cause_confidence", 0.5)), 3),
            "hallucination_rate": 0.0,
            "retry_count":        retrying.get("root_cause_analyzer", 0),
            "avg_confidence":     round(float(rca_out.get("root_cause_confidence", 0.5)), 3),
            "latency_ms":         round(float(times.get("Root_Cause_Analyzer", 0)) * 1000, 1),
        }

    # Global Reviewer
    gr_out = state.get("global_reviewer_output") or {}
    if gr_out:
        scorecard["global_reviewer"] = {
            "accuracy":           round(int(gr_out.get("score", 60)) / 100, 3),
            "hallucination_rate": 0.0,
            "retry_count":        retrying.get("global_reviewer", 0),
            "avg_confidence":     round(int(gr_out.get("score", 60)) / 100, 3),
            "latency_ms":         round(float(times.get("Global_Reviewer", 0)) * 1000, 1),
        }

    return scorecard


# =============================================================================
# INVESTIGATION METADATA
# =============================================================================

def _build_investigation_meta(state: dict) -> dict[str, Any]:
    """Extract high-level investigation metadata for the report."""
    human_qs = state.get("human_questions") or []
    hall_count = len(state.get("review_hallucinations") or [])
    verified_rcs = state.get("verified_root_causes") or []
    candidate_rcs = state.get("candidate_root_causes") or []
    times = state.get("execution_times") or {}

    return {
        "investigation_id":    state.get("investigation_id", ""),
        "email_category":      state.get("email_category", ""),
        "scope_status":        state.get("scope_status", ""),
        "outcome":             state.get("validation_decision", "APPROVED"),
        "retry_count":         state.get("coordinator_iteration", 0) or 0,
        "questions_asked":     len(human_qs),
        "hallucination_count": hall_count,
        "total_latency_ms":    round(sum(float(v) for v in times.values()) * 1000, 1),
        "verified_rcs":        len(verified_rcs),
        "candidate_rcs":       len(candidate_rcs),
        "review_score":        state.get("review_score", 0),
        "timestamp":           datetime.now(timezone.utc).isoformat(),
    }


# =============================================================================
# CASE LIBRARY ELIGIBILITY
# =============================================================================

def is_case_library_eligible(state: dict, overall_score: float) -> bool:
    """
    Returns True when the investigation is high-quality enough for the Case Library.
    Requirements: score ≥ 0.65, APPROVED outcome, at least one verified root cause.
    """
    return (
        overall_score >= 0.65
        and state.get("validation_decision", "") == "APPROVED"
        and bool(state.get("verified_root_causes"))
    )


def build_case_library_entry(state: dict, overall_score: float) -> dict[str, Any]:
    """Build a Case Library entry from a high-quality investigation."""
    verified_rcs = state.get("verified_root_causes") or []
    return {
        "case_id":        f"CASE-{state.get('investigation_id', uuid.uuid4().hex[:8])}",
        "investigation_id": state.get("investigation_id", ""),
        "email_category": state.get("email_category", ""),
        "problem_summary": (
            f"{state.get('business_domain', 'Unknown')} / "
            f"{state.get('affected_feature') or 'Unknown feature'}"
        ),
        "root_causes":    [
            {
                "cause":          rc.get("cause", ""),
                "confidence":     rc.get("confidence", 0.0),
                "fix_suggestion": rc.get("fix_suggestion", ""),
                "priority":       rc.get("priority", "medium"),
                "category":       rc.get("category", "unknown"),
            }
            for rc in verified_rcs[:5]
        ],
        "fix_suggestions": [
            rc.get("fix_suggestion", "") for rc in verified_rcs if rc.get("fix_suggestion")
        ],
        "quality_score":  round(overall_score, 3),
        "outcome":        state.get("validation_decision", "APPROVED"),
        "evidence_count": len(state.get("verified_facts") or []),
        "timestamp":      datetime.now(timezone.utc).isoformat(),
    }


# =============================================================================
# MAIN EVALUATION ENTRY POINT
# =============================================================================

def evaluate_investigation(state: dict) -> dict[str, Any]:
    """
    Evaluate a completed investigation.

    Input:  InvestigationState (or compatible dict)
    Output: EvaluationReport dict — stored by evaluation_store.py

    Zero side effects — pure function.
    No LLM calls. No state mutations. No I/O.
    """
    dim_scores = {
        "business":          _score_business(state),
        "technical":         _score_technical(state),
        "evidence":          _score_evidence(state),
        "root_cause":        _score_root_cause(state),
        "human_interaction": _score_human_interaction(state),
        "retrieval":         _score_retrieval(state),
        "runtime":           _score_runtime(state),
    }

    overall = sum(
        dim_scores[dim]["score"] * weight
        for dim, weight in _DIM_WEIGHTS.items()
    )
    overall = round(overall, 3)

    grade = next(
        g for threshold, g in _GRADE_THRESHOLDS if overall >= threshold
    )

    meta = _build_investigation_meta(state)
    agent_scorecard = _build_agent_scorecard(state)

    # Build alert-check summary dict
    alert_summary: dict[str, Any] = {
        **meta,
        "overall_score": overall,
        "dimension_scores": {d: s["score"] for d, s in dim_scores.items()},
    }
    alerts = [
        {"id": rule["id"], "level": rule["level"], "message": rule["message"]}
        for rule in _ALERT_RULES
        if rule["check"](alert_summary)
    ]

    is_eligible = is_case_library_eligible(state, overall)
    case_entry  = build_case_library_entry(state, overall) if is_eligible else None

    return {
        "evaluation_id":       f"EVAL-{uuid.uuid4().hex[:8].upper()}",
        "investigation_id":    meta["investigation_id"],
        "timestamp":           meta["timestamp"],
        "email_category":      meta["email_category"],
        "scope_status":        meta["scope_status"],
        "outcome":             meta["outcome"],
        # Scores
        "overall_score":       overall,
        "quality_grade":       grade,
        "dimension_scores":    {d: s["score"] for d, s in dim_scores.items()},
        "dimension_details":   dim_scores,
        # Investigation metrics
        "retry_count":         meta["retry_count"],
        "questions_asked":     meta["questions_asked"],
        "hallucination_count": meta["hallucination_count"],
        "total_latency_ms":    meta["total_latency_ms"],
        "verified_rcs":        meta["verified_rcs"],
        "review_score":        meta["review_score"],
        # Per-agent scorecard
        "agent_scorecard":     agent_scorecard,
        # Alerts
        "alerts":              alerts,
        "alert_count":         len(alerts),
        # Case Library
        "case_library_eligible": is_eligible,
        "case_entry":            case_entry,
    }
