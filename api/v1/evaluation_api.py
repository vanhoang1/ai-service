"""
api/v1/evaluation_api.py — Evaluation Framework REST endpoints.

Endpoints:
  GET  /api/v1/evaluation/dashboard                    → aggregate quality dashboard
  GET  /api/v1/evaluation/{investigation_id}           → evaluation for one investigation
  POST /api/v1/evaluation/feedback/{investigation_id}  → submit human feedback
  GET  /api/v1/evaluation/case-library                 → browse Case Library
  GET  /api/v1/evaluation/regressions                  → regression history
  GET  /api/v1/evaluation/agent-leaderboard            → per-agent average metrics
  GET  /api/v1/evaluation/alerts                       → active alerts (last 24h)
  POST /api/v1/evaluation/trigger/{investigation_id}   → re-run evaluation on demand

All endpoints are READ-ONLY (except feedback and trigger).
Evaluation Framework does NOT modify investigation state.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel

logger = logging.getLogger("api.v1.evaluation")

router = APIRouter(prefix="/api/v1/evaluation", tags=["evaluation"])


# =============================================================================
# REQUEST / RESPONSE MODELS
# =============================================================================

class FeedbackRequest(BaseModel):
    feedback_type: Literal["correct", "incorrect", "helpful", "not_helpful"]
    comment:       Optional[str] = ""


class FeedbackResponse(BaseModel):
    feedback_id:      str
    investigation_id: str
    feedback_type:    str
    status:           str = "saved"


# =============================================================================
# DASHBOARD
# =============================================================================

@router.get("/dashboard", summary="Quality Dashboard — aggregate metrics")
def get_dashboard(days: int = Query(default=30, ge=1, le=365)):
    """
    Returns aggregate quality metrics for the last `days` days.

    Includes:
      - average_score across all dimensions
      - grade distribution (A/B/C/D/F)
      - outcome distribution (APPROVED vs NEEDS_HUMAN)
      - per-dimension averages
      - top alert types
      - last 10 evaluations for trend chart
    """
    try:
        from evaluation_store import get_dashboard_stats
        return get_dashboard_stats(days=days)
    except Exception as exc:
        logger.exception("Dashboard stats error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# EVALUATION DETAIL
# =============================================================================

@router.get("/{investigation_id}", summary="Evaluation Report for one investigation")
def get_evaluation(investigation_id: str):
    """
    Returns the full EvaluationReport for a specific investigation.
    Includes: dimension scores, agent scorecard, alerts, case eligibility.
    """
    try:
        from evaluation_store import get_evaluation as _get
        result = _get(investigation_id)
        if not result:
            raise HTTPException(
                status_code=404,
                detail=f"No evaluation found for investigation '{investigation_id}'",
            )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Get evaluation error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# HUMAN FEEDBACK
# =============================================================================

@router.post("/feedback/{investigation_id}", response_model=FeedbackResponse, summary="Submit human feedback")
def submit_feedback(investigation_id: str, req: FeedbackRequest):
    """
    Record human feedback (correct/incorrect/helpful/not_helpful) linked to an investigation.
    Feedback is stored and used for quality trend analysis.
    """
    try:
        from evaluation_store import save_feedback
        fid = save_feedback(
            investigation_id=investigation_id,
            feedback_type=req.feedback_type,
            comment=req.comment or "",
        )
        return FeedbackResponse(
            feedback_id=fid,
            investigation_id=investigation_id,
            feedback_type=req.feedback_type,
        )
    except Exception as exc:
        logger.exception("Save feedback error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# CASE LIBRARY
# =============================================================================

@router.get("/case-library", summary="Browse Case Library")
def get_case_library(
    limit:    int            = Query(default=20, ge=1, le=100),
    offset:   int            = Query(default=0, ge=0),
    category: Optional[str] = Query(default=None),
    min_score: float         = Query(default=0.0, ge=0.0, le=1.0),
):
    """
    Browse high-quality investigations saved to the Case Library.

    Each case includes: problem_summary, root_causes, fix_suggestions, quality_score.
    Cases are sorted by quality_score descending.
    """
    try:
        from evaluation_store import get_case_library as _get_cases
        cases = _get_cases(limit=limit, offset=offset, category=category, min_score=min_score)
        return {"cases": cases, "count": len(cases), "offset": offset}
    except Exception as exc:
        logger.exception("Case library error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# REGRESSION HISTORY
# =============================================================================

@router.get("/regressions", summary="Regression detection history")
def get_regressions(limit: int = Query(default=20, ge=1, le=100)):
    """
    Returns detected quality regression events.

    A regression is logged when a dimension's score drops more than 10% (WARNING)
    or 20% (ALERT) below the rolling 10-investigation average.
    """
    try:
        from evaluation_store import get_regression_history
        return {"regressions": get_regression_history(limit=limit)}
    except Exception as exc:
        logger.exception("Regression history error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# AGENT LEADERBOARD
# =============================================================================

@router.get("/agent-leaderboard", summary="Per-agent average performance metrics")
def get_agent_leaderboard():
    """
    Returns per-agent average scores across all evaluations.

    Metrics per agent:
      - avg_accuracy      (0.0–1.0)
      - avg_confidence    (0.0–1.0)
      - avg_latency_ms
      - total_retries
      - sample_count      (how many evaluations included this agent)

    Sorted by avg_accuracy descending.
    """
    try:
        from evaluation_store import get_agent_leaderboard as _get_lb
        return {"agents": _get_lb()}
    except Exception as exc:
        logger.exception("Agent leaderboard error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# ACTIVE ALERTS
# =============================================================================

@router.get("/alerts", summary="Active quality alerts (last N hours)")
def get_alerts(hours: int = Query(default=24, ge=1, le=168)):
    """
    Returns quality alerts from evaluations in the last `hours` hours.

    Alert levels:
      warning  — degraded quality, human attention recommended
      alert    — significantly degraded, investigation output may be unreliable
      critical — severe quality failure, do not use output without human review
    """
    try:
        from evaluation_store import get_active_alerts
        alerts = get_active_alerts(since_hours=hours)
        return {
            "alerts":      alerts,
            "count":       len(alerts),
            "since_hours": hours,
        }
    except Exception as exc:
        logger.exception("Alerts error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# ON-DEMAND RE-EVALUATION
# =============================================================================

@router.post("/trigger/{investigation_id}", summary="Re-run evaluation on a completed investigation")
def trigger_evaluation(investigation_id: str, background_tasks: BackgroundTasks):
    """
    Re-run evaluation for an investigation that has already been completed.

    Looks up the final state from workspace mail_out files and re-evaluates.
    Runs in the background — returns immediately.
    """
    background_tasks.add_task(_run_evaluation_from_mail_out, investigation_id)
    return {
        "status":           "triggered",
        "investigation_id": investigation_id,
        "message":          "Evaluation is running in the background",
    }


def _run_evaluation_from_mail_out(investigation_id: str) -> None:
    """Background task: load state from mail_out and re-evaluate."""
    import json
    import os
    from pathlib import Path

    work_dir = Path(os.getenv("WORK_DIR", r"D:\Work"))
    mail_out = work_dir / "mail_out"

    # Search for the investigation's output file
    for candidate in mail_out.glob(f"*{investigation_id}*.json"):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            state = data if isinstance(data, dict) else {}
            if not state.get("investigation_id"):
                continue

            from agents.evaluation_framework import evaluate_investigation
            from evaluation_store import save_evaluation

            report = evaluate_investigation(state)
            save_evaluation(report)
            logger.info("Re-evaluation complete for %s → score=%.3f", investigation_id, report["overall_score"])
            return
        except Exception as exc:
            logger.warning("Re-evaluation failed for %s: %s", investigation_id, exc)

    logger.warning("No mail_out file found for investigation %s", investigation_id)
