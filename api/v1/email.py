"""
api/v1/email.py — Email analysis endpoint (versioned).

POST /api/v1/analyze-email
  Gửi nội dung email → ADMIN_EMAIL pipeline → kết quả phân tích đồng bộ.

Input JSON:
  {
    "body":     "Nội dung email...",
    "subject":  "Tiêu đề (optional)",
    "sender":   "admin@gift-shop.vn (optional)",
    "priority": "high|normal|low (optional)"
  }

Output JSON:
  {
    "success":         true,
    "email_category":  "bug_report|feature_request|support_request|business_request|other",
    "email_category_confidence": 0.9,
    "final_report":    "...",
    "email_draft":     "...",
    "handler_output":  "...",
    "review_score":    85,
    "review_approved": true,
    "processing_time_ms": 1234
  }
"""

import logging
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger("api.v1.email")

router = APIRouter(prefix="/api/v1", tags=["email"])


class EmailRequest(BaseModel):
    body: str
    subject: str | None = None
    sender: str | None = None
    priority: str | None = "normal"


class EmailResponse(BaseModel):
    success: bool
    email_category: str | None = None
    email_category_confidence: float | None = None
    final_report: str | None = None
    email_draft: str | None = None
    handler_output: str | None = None
    review_score: int | None = None
    review_approved: bool | None = None
    processing_time_ms: int = 0
    error: str | None = None


@router.post("/analyze-email", response_model=EmailResponse, summary="Phân tích email Admin")
async def analyze_email(req: EmailRequest):
    """
    Chạy toàn bộ ADMIN_EMAIL pipeline:
      Email_Classifier
        → Feature_Analyst | Support_Handler | Business_Analyst | Agent_Investigator
        → Agent_Reviewer (max 2 revisions)
        → Global_Reviewer (QA gate)
        → Agent_Reporter

    Trả về JSON đồng bộ (không phải stream) — phù hợp cho webhook hoặc API tích hợp.
    """
    body = req.body.strip()
    if not body:
        raise HTTPException(status_code=422, detail="Email body không được để trống")

    from orchestrator import orchestrator_graph

    start_ms = time.monotonic()

    payload: dict = {}
    if req.subject:
        payload["subject"] = req.subject
    if req.sender:
        payload["from"] = req.sender
    if req.priority:
        payload["priority"] = req.priority

    state_input = {
        "request_type": "ADMIN_EMAIL",
        "raw_email":    body,
        "payload":      payload or None,
    }

    try:
        result = await _run_sync(orchestrator_graph, state_input)
    except Exception as exc:
        logger.error("analyze-email error: %s", exc, exc_info=True)
        elapsed = int((time.monotonic() - start_ms) * 1000)
        return EmailResponse(
            success=False,
            processing_time_ms=elapsed,
            error=str(exc),
        )

    elapsed = int((time.monotonic() - start_ms) * 1000)
    logger.info(
        "analyze-email done category=%s score=%s time=%dms",
        result.get("email_category"),
        result.get("global_review_score"),
        elapsed,
    )

    return EmailResponse(
        success=True,
        email_category=result.get("email_category"),
        email_category_confidence=result.get("email_category_confidence"),
        final_report=result.get("final_report") or result.get("handler_output"),
        email_draft=result.get("email_draft"),
        handler_output=result.get("handler_output"),
        review_score=result.get("global_review_score"),
        review_approved=result.get("global_review_approved"),
        processing_time_ms=elapsed,
    )


import asyncio


async def _run_sync(graph, state_input: dict) -> dict:
    """Chạy LangGraph invoke trong executor để không block event loop."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, graph.invoke, state_input)
