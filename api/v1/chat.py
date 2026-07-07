"""
api/v1/chat.py — Chat endpoint (versioned).

POST /api/v1/chat
  Gửi tin nhắn → nhận SSE stream phản hồi từ orchestrator (USER_CHAT path).
  Tương thích với endpoint /chat gốc nhưng sử dụng orchestrator_graph mới.

SSE event types:
  {"type": "status",     "text": "..."}
  {"type": "classified", "category": "...", "keywords": [...]}
  {"type": "response",   "text": "...", "metadata": {...}}
  {"type": "error",      "message": "..."}
  {"type": "done"}
"""

import asyncio
import json
import logging

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger("api.v1.chat")

router = APIRouter(prefix="/api/v1", tags=["chat"])


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


@router.post("/chat", summary="Chat với AI (SSE stream)")
async def chat(req: ChatRequest):
    """
    Gửi câu hỏi đến USER_CHAT pipeline, nhận phản hồi qua SSE.

    Pipeline:
      Request_Classifier → user_subgraph
        → Request_Intake (phân loại + từ khóa)
        → [ErrorExpert | DBExpert | FeatureExpert | GeneralQA]
        → Guardrails_Response
    """
    loop = asyncio.get_event_loop()

    async def event_stream():
        question = req.message.strip()
        if not question:
            yield f"data: {json.dumps({'type': 'error', 'message': 'Tin nhắn không được để trống'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        from orchestrator import orchestrator_graph
        from core.ai_gateway import get_ai_gateway as _get_gateway
        from semantic_cache import get_semantic_cache
        from observability import get_tracer, set_current_trace

        cache = get_semantic_cache()

        # ── 1. Semantic cache lookup ──────────────────────────────────────────
        yield f"data: {json.dumps({'type': 'status', 'text': 'Kiểm tra cache...'})}\n\n"
        try:
            cache_result = await loop.run_in_executor(None, cache.lookup, question)
        except Exception as exc:
            logger.warning("Cache lookup error: %s", exc)
            cache_result = None

        if cache_result and cache_result.hit and cache_result.entry:
            entry   = cache_result.entry
            sim_pct = round(cache_result.similarity * 100, 1)
            logger.info("CACHE HIT sim=%.4f", cache_result.similarity)
            try:
                tracer    = get_tracer()
                trace_ctx = tracer.start_trace(question)
                trace_ctx.mark_cache(hit=True, similarity=cache_result.similarity,
                                     elapsed_ms=cache_result.elapsed_ms)
                trace_ctx.mark_classified(entry.category, [])
                trace_ctx.finish(success=True)
            except Exception:
                pass
            yield f"data: {json.dumps({'type': 'status', 'text': f'Cache hit! Tương đồng: {sim_pct}%'})}\n\n"
            yield f"data: {json.dumps({'type': 'classified', 'category': entry.category, 'keywords': []})}\n\n"
            yield f"data: {json.dumps({'type': 'response', 'text': entry.response, 'category': entry.category, 'keywords': [], 'metadata': {**entry.metadata, 'cache_hit': True}})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        # ── 2. Orchestrator pipeline ───────────────────────────────────────────
        trace_ctx       = None
        response_text   = ""
        final_category  = "general"
        final_keywords: list = []
        final_metadata: dict = {}
        pipeline_error  = ""

        try:
            tracer    = get_tracer()
            trace_ctx = tracer.start_trace(question)
            set_current_trace(trace_ctx)
        except Exception as exc:
            logger.warning("Trace start error: %s", exc)

        try:
            intake_model = _get_gateway().get_active_config().get("intake", {}).get("model", "")
            yield f"data: {json.dumps({'type': 'status', 'text': f'Đang phân tích với {intake_model}...'})}\n\n"

            state_input = {
                "request_type": "USER_CHAT",
                "raw_email":    question,
                "payload":      {"session_id": req.session_id} if req.session_id else None,
            }

            # subgraphs=True is required: user_subgraph/admin_subgraph are compiled
            # sub-graphs added as single nodes on orchestrator_graph, so without it
            # "updates" chunks are only ever keyed by the top-level node name
            # (Request_Classifier / user_subgraph) and inner nodes like
            # Request_Intake / RAG_*_Expert / Guardrails_Response never appear.
            # The trailing ns=() chunk keyed "user_subgraph" (the subgraph's
            # aggregate output) is intentionally ignored below — its name matches
            # neither branch, same as today.
            async for ns, chunk in orchestrator_graph.astream(
                state_input, stream_mode="updates", subgraphs=True
            ):
                for node_name, node_output in chunk.items():
                    # Intake node → emit classified event
                    if node_name in ("Request_Intake", "intake"):
                        final_category = node_output.get("category") or "general"
                        final_keywords = node_output.get("search_keywords") or []
                        if trace_ctx:
                            try:
                                trace_ctx.mark_classified(final_category, final_keywords)
                            except Exception:
                                pass
                        yield f"data: {json.dumps({'type': 'classified', 'category': final_category, 'keywords': final_keywords})}\n\n"
                        yield f"data: {json.dumps({'type': 'status', 'text': 'Đang tra cứu Knowledge Base...'})}\n\n"

                    # Expert nodes → emit response
                    elif "expert" in node_name.lower() or node_name in (
                        "ErrorExpertNode", "DBExpertNode", "FeatureExpertNode", "GeneralQANode",
                        "Guardrails_Response",
                    ):
                        resp = node_output.get("final_response") or ""
                        if resp:
                            response_text   = resp
                            final_category  = node_output.get("category", final_category) or final_category
                            final_keywords  = node_output.get("search_keywords", final_keywords)
                            final_metadata  = node_output.get("metadata") or {}
                            yield f"data: {json.dumps({'type': 'response', 'text': response_text, 'category': final_category, 'keywords': final_keywords, 'metadata': final_metadata})}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as exc:
            pipeline_error = str(exc)
            logger.error("chat/v1 stream error: %s", exc, exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': pipeline_error})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        finally:
            # ── Cache store ────────────────────────────────────────────────────
            if response_text and not pipeline_error:
                try:
                    await loop.run_in_executor(
                        None,
                        lambda: cache.store(
                            query=question,
                            response=response_text,
                            category=final_category,
                            metadata=final_metadata,
                        ),
                    )
                except Exception as exc:
                    logger.debug("Cache store error: %s", exc)
            # ── Finish trace ───────────────────────────────────────────────────
            if trace_ctx:
                try:
                    trace_ctx.finish(success=not bool(pipeline_error), error=pipeline_error)
                except Exception:
                    pass

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache, no-transform",
            "Connection":        "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
