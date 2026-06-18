"""
api/v1/testing.py — AI Testing Center backend endpoints.

GET  /api/v1/testing/history              — list test run history
GET  /api/v1/testing/history/{run_id}     — single run detail
DELETE /api/v1/testing/history/{run_id}   — delete a run record
GET  /api/v1/testing/kb/health            — ChromaDB collection health
POST /api/v1/testing/retrieval            — test retrieval quality
POST /api/v1/testing/analyze              — AI analysis of a test failure
POST /api/v1/testing/performance          — HTTP latency benchmark
POST /api/v1/testing/workflow             — run AI email pipeline test
"""
from __future__ import annotations

import json
import logging
import time
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger("testing.api")
router = APIRouter(prefix="/api/v1/testing", tags=["testing"])


# =============================================================================
# HISTORY ENDPOINTS
# =============================================================================

@router.get("/history")
async def list_history(limit: int = 50) -> list[dict]:
    try:
        from services.pytest_service import get_history_db
        return get_history_db().list_runs(limit=limit)
    except Exception as exc:
        logger.warning("history list failed: %s", exc)
        return []


@router.get("/history/{run_id}")
async def get_history_run(run_id: str) -> dict:
    try:
        from services.pytest_service import get_history_db
        run = get_history_db().get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        return run
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.delete("/history/{run_id}")
async def delete_history_run(run_id: str) -> dict:
    try:
        from services.pytest_service import get_history_db
        get_history_db().delete_run(run_id)
        return {"deleted": True, "run_id": run_id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# KB HEALTH CHECK
# =============================================================================

@router.get("/kb/health")
async def kb_health() -> dict:
    """Check ChromaDB vector store collection health."""
    try:
        from kb_registry import get_kb_instance
        kb     = get_kb_instance()
        stats: dict = {}
        total  = 0
        for col in ("business", "technical", "source_code"):
            try:
                count = kb._resolve_store(col)._collection.count()
                stats[col] = {"count": count, "ok": True}
                total += count
            except Exception as exc:
                stats[col] = {"count": 0, "ok": False, "error": str(exc)}
        return {
            "ok":            all(v["ok"] for v in stats.values()),
            "total_vectors": total,
            "collections":   stats,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "total_vectors": 0, "collections": {}}


# =============================================================================
# RETRIEVAL TEST
# =============================================================================

class RetrievalRequest(BaseModel):
    query:      str
    collection: str = "technical"
    top_k:      int = 5


@router.post("/retrieval")
async def test_retrieval(req: RetrievalRequest) -> dict:
    """Test retrieval quality for a free-form query."""
    t0 = time.perf_counter()
    try:
        from kb_registry import get_kb_instance
        kb      = get_kb_instance()
        # query_knowledge(collection_name, query, top_k) — collection is first arg
        results = kb.query_knowledge(req.collection, req.query, top_k=req.top_k)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "ok":          True,
            "query":       req.query,
            "collection":  req.collection,
            "results":     results,
            "count":       len(results),
            "latency_ms":  elapsed,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "results": [], "count": 0}


# =============================================================================
# AI FAILURE ANALYSIS
# =============================================================================

class AnalysisRequest(BaseModel):
    test_name:       str
    failure_message: str
    traceback:       str
    stdout:          str = ""


_ANALYSIS_PROMPT = """\
You are an expert AI system debugger. Analyze this pytest test failure and give a concise diagnosis.

Test: {test_name}
Failure: {message}
Traceback:
{traceback}
{stdout_section}

Reply with ONLY valid JSON (no markdown fences):
{{
  "root_cause": "one sentence explanation",
  "possible_fix": "concrete actionable fix",
  "related_files": ["file1.py", "file2.py"],
  "confidence": 85,
  "category": "assertion|import|runtime|timeout|network|data|config|other"
}}"""


@router.post("/analyze")
async def analyze_failure(req: AnalysisRequest) -> dict:
    """Use the project LLM to analyze a test failure and suggest a root cause fix."""
    try:
        from llm_router import LLMRouter
        llm    = LLMRouter.get("intake")
        stdout = f"\nCaptured output:\n{req.stdout[:400]}" if req.stdout else ""
        prompt = _ANALYSIS_PROMPT.format(
            test_name = req.test_name,
            message   = req.failure_message[:400],
            traceback = req.traceback[:1200],
            stdout_section = stdout,
        )
        response = llm.invoke(prompt)
        content  = getattr(response, "content", str(response)).strip()
        content  = content.lstrip("```json").lstrip("```").rstrip("```").strip()
        data = json.loads(content)
        return {"ok": True, **data}
    except Exception as exc:
        return {
            "ok":           False,
            "error":        str(exc),
            "root_cause":   "AI analysis unavailable — check if AI service is running",
            "possible_fix": "Start Ollama / AI service then retry",
            "related_files": [],
            "confidence":   0,
            "category":     "other",
        }


# =============================================================================
# PERFORMANCE BENCHMARK
# =============================================================================

class BenchmarkRequest(BaseModel):
    endpoint:       str = "/api/v1/health"
    requests_count: int = 20
    concurrency:    int = 1


@router.post("/performance")
async def performance_benchmark(req: BenchmarkRequest) -> dict:
    """Simple sequential HTTP latency benchmark against a local endpoint."""
    import httpx
    base = "http://localhost:8000"
    url  = f"{base}{req.endpoint}"
    count = min(req.requests_count, 200)
    latencies: list[float] = []
    errors: list[str] = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        for _ in range(count):
            t0 = time.perf_counter()
            try:
                r = await client.get(url)
                latencies.append((time.perf_counter() - t0) * 1000)
            except Exception as exc:
                errors.append(str(exc))
                latencies.append(15000.0)

    if not latencies:
        return {"ok": False, "error": "No requests completed"}

    latencies.sort()
    n   = len(latencies)
    avg = sum(latencies) / n

    def _pct(p: float) -> float:
        return round(latencies[min(int(n * p), n - 1)], 1)

    return {
        "ok":        True,
        "endpoint":  req.endpoint,
        "requests":  count,
        "completed": count - len(errors),
        "errors":    len(errors),
        "avg_ms":    round(avg, 1),
        "min_ms":    round(latencies[0], 1),
        "max_ms":    round(latencies[-1], 1),
        "p50_ms":    _pct(0.50),
        "p95_ms":    _pct(0.95),
        "p99_ms":    _pct(0.99),
        "throughput_rps": round(1000 / avg, 1) if avg > 0 else 0,
    }


# =============================================================================
# WORKFLOW TEST  (AI email pipeline test)
# =============================================================================

class WorkflowTestRequest(BaseModel):
    email_body:    str
    subject:       str  = "Test Email"
    sender:        str  = "test@example.com"
    email_category: Optional[str] = None


@router.post("/workflow")
async def workflow_test(req: WorkflowTestRequest) -> dict:
    """Run a test email through the full ADMIN_EMAIL analysis pipeline."""
    t0 = time.perf_counter()
    try:
        from agents.orchestrator import orchestrator_graph
        inputs: dict = {
            "pipeline":    "ADMIN_EMAIL",
            "raw_email":   req.email_body,
            "subject":     req.subject,
            "sender":      req.sender,
        }
        if req.email_category:
            inputs["email_category"] = req.email_category

        result  = orchestrator_graph.invoke(inputs)
        elapsed = round((time.perf_counter() - t0), 2)

        return {
            "ok":             True,
            "elapsed_s":      elapsed,
            "scope_status":   result.get("scope_status", "unknown"),
            "email_category": result.get("email_category"),
            "final_report":   (result.get("final_report") or "")[:2000],
            "global_score":   result.get("global_review_score"),
            "approved":       result.get("global_review_approved"),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "elapsed_s": 0}
