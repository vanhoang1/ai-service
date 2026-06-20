"""
agents/investigation_graph.py — Coordinator-Centric Multi-Agent Investigation Platform.

Topology:
    START
      ↓
    Investigation_Coordinator (Init)
      [Classify email | Extract entities | Query all 3 KB collections |
       Identify known/unknown objects | Build coordinator_context | Schedule agents]
      ↓ IN_SCOPE / PARTIAL
    Business_Analyst     ← reads coordinator_context only, no self-retrieval
      ↓
    Support_Analyst      ← reads coordinator_context only
      ↓
    Technical_Analyst    ← reads coordinator_context only
      ↓
    Evidence_Collector   ← reads coordinator_context + analyst outputs
      ↓
    Root_Cause_Analyzer  ← returns candidate_root_causes (NOT verified)
      ↓
    Investigation_Coordinator (Validate)
      [Cross-validate claims against coordinator_context |
       Verify root causes against known_objects |
       ONLY node allowed to generate human_questions]
      ├─ NEEDS_HUMAN  → Human_Review → END
      ├─ RERUN_AGENT  → [target agent] → … → Coordinator_Validate (loop, max 2×)
      └─ APPROVED     → Global_Reviewer (score only) → Reporter → END

    OUT_OF_SCOPE from Init → Human_Review → END

Design invariants:
    1. Coordinator builds all context upfront — agents READ, never retrieve
    2. Root_Cause_Analyzer returns candidates only — coordinator verifies
    3. human_questions generated ONLY in Coordinator_Validate
    4. Global_Reviewer scores only: completeness + writing quality + consistency
    5. Any claim not found in coordinator_context is marked Unknown, never fabricated
"""

from __future__ import annotations

import json as _json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable
from langgraph.graph import END, START, StateGraph

from agents.investigation_state import InvestigationState
from llm_router import LLMRouter

logger = logging.getLogger("investigation_graph")

_ROOT = str(Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# =============================================================================
# CONSTANTS
# =============================================================================

MAX_COORDINATOR_ITERATIONS = 2   # coordinator validate loop cap before force-approve
PASS_SCORE                 = 70  # minimum global reviewer score (not a gate — just informational)


# =============================================================================
# SHARED UTILITIES
# =============================================================================

def _llm_invoke(llm, system: str, user: str) -> str:
    """Invoke LLM with system + user messages; return content string."""
    msgs = [SystemMessage(content=system), HumanMessage(content=user)]
    try:
        resp = llm.invoke(msgs)
        return resp.content if hasattr(resp, "content") else str(resp)
    except Exception as exc:
        logger.exception("LLM invoke failed: %s", exc)
        return ""


def _parse_json(text: str, fallback: dict) -> dict:
    """Parse JSON from LLM output with three fallback strategies."""
    if not text:
        return fallback
    try:
        result = _json.loads(text)
        return result if isinstance(result, dict) else fallback
    except _json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if m:
        try:
            return _json.loads(m.group(1))
        except _json.JSONDecodeError:
            pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return _json.loads(m.group(0))
        except _json.JSONDecodeError:
            pass
    logger.warning("JSON parse failed — using fallback")
    return fallback


def _parse_list(text: str, fallback: list) -> list:
    """Parse JSON array from LLM output."""
    if not text:
        return fallback
    try:
        result = _json.loads(text)
        if isinstance(result, list):
            return result
        for val in (result.values() if isinstance(result, dict) else []):
            if isinstance(val, list):
                return val
    except _json.JSONDecodeError:
        pass
    m = re.search(r"\[[\s\S]*\]", text)
    if m:
        try:
            result = _json.loads(m.group(0))
            if isinstance(result, list):
                return result
        except _json.JSONDecodeError:
            pass
    return fallback


def _kb_search(query: str, collection: str = "business_collection", n: int = 5) -> str:
    """Search KB and return formatted context string."""
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        results = kb.search(query, collection_name=collection, n_results=n)
        if not results:
            return "(Không tìm thấy ngữ cảnh liên quan)"
        return "\n\n".join(
            f"[{i+1}] {r.get('content', r.get('page_content', ''))[:600]}"
            for i, r in enumerate(results)
        )
    except Exception as exc:
        logger.warning("KB search error (%s): %s", collection, exc)
        return "(Knowledge base không khả dụng)"


def _kb_search_raw(query: str, collection: str = "business_collection", n: int = 5) -> list[dict]:
    """Search KB and return raw result dicts (with content + metadata)."""
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        results = kb.search(query, collection_name=collection, n_results=n)
        return results if isinstance(results, list) else []
    except Exception as exc:
        logger.warning("KB raw search error (%s): %s", collection, exc)
        return []


def _append_log(state: InvestigationState, msg: str) -> list[str]:
    logs = list(state.get("investigation_logs") or [])
    logs.append(msg)
    return logs


def _update_times(state: InvestigationState, node: str, elapsed: float) -> dict[str, float]:
    times = dict(state.get("execution_times") or {})
    times[node] = round(elapsed, 3)
    return times


def _analyst_summary(output: dict | None, name: str) -> str:
    """Summarize analyst output for embedding in other nodes' prompts."""
    if not output:
        return f"[{name}] Chưa có output"
    lines = [f"=== {name} ==="]
    for k, v in output.items():
        if isinstance(v, list):
            lines.append(f"{k}: " + "; ".join(str(x) for x in v[:5]))
        elif isinstance(v, dict):
            lines.append(f"{k}: {_json.dumps(v, ensure_ascii=False)[:300]}")
        else:
            lines.append(f"{k}: {str(v)[:300]}")
    return "\n".join(lines)


# =============================================================================
# COORDINATOR INIT — PRIVATE HELPERS
# =============================================================================

# Heuristic signals for email classification
_CATEGORY_SIGNALS: dict[str, list[str]] = {
    "bug_report": [
        "lỗi", "bug", "crash", "error", "không hoạt động", "sập", "fail",
        "exception", "stack trace", "bước tái hiện", "reproduce",
    ],
    "feature_request": [
        "tính năng mới", "yêu cầu thêm", "muốn có", "đề xuất", "feature",
        "nâng cấp", "thêm chức năng", "cải thiện",
    ],
    "support_request": [
        "hỗ trợ", "hướng dẫn", "cách sử dụng", "làm thế nào", "how to",
        "support", "giải thích", "không biết",
    ],
    "architecture_review": [
        "kiến trúc", "architecture", "thiết kế hệ thống", "review hệ thống",
        "audit", "scalability", "performance review",
    ],
    "investigation_request": [
        "điều tra", "investigate", "phân tích nguyên nhân", "root cause",
        "tại sao", "why", "nguyên nhân",
    ],
}


def _classify_email(llm, email_text: str) -> tuple[str, float, str]:
    """Classify email: heuristic first, LLM fallback. Returns (category, confidence, reasoning)."""
    lower = email_text.lower()
    scores: dict[str, int] = {cat: 0 for cat in _CATEGORY_SIGNALS}
    for cat, signals in _CATEGORY_SIGNALS.items():
        for sig in signals:
            if sig in lower:
                scores[cat] += 1

    best_cat  = max(scores, key=lambda c: scores[c])
    best_score = scores[best_cat]
    total_hits = sum(scores.values())

    # If clear winner (≥40% of hits, ≥2 signals) use heuristic
    if best_score >= 2 and total_hits > 0 and best_score / total_hits >= 0.4:
        confidence = min(0.95, 0.5 + best_score * 0.1)
        reasoning  = f"Heuristic: {best_score} signal(s) cho '{best_cat}'"
        return best_cat, confidence, reasoning

    # LLM fallback
    system = (
        "Bạn là Email Classifier cho hệ thống Gift-Shop AI. "
        "Phân loại email theo đúng 1 trong 6 categories. "
        "Chỉ trả về JSON hợp lệ."
    )
    user = f"""Phân loại email sau:

{email_text[:2000]}

Trả về JSON:
{{
  "category": "<feature_request|support_request|bug_report|architecture_review|investigation_request|general_question>",
  "confidence": <0.0-1.0>,
  "reasoning": "<lý do 1 câu>"
}}"""

    raw  = _llm_invoke(llm, system, user)
    data = _parse_json(raw, {
        "category": "investigation_request",
        "confidence": 0.5,
        "reasoning": "LLM fallback",
    })
    return (
        str(data.get("category", "investigation_request")),
        float(data.get("confidence", 0.5)),
        str(data.get("reasoning", "")),
    )


def _extract_entities(llm, email_text: str, category: str) -> list[str]:
    """Extract named entities from email: system names, object names, IDs, API paths."""
    system = (
        "Bạn là Entity Extractor. Từ email, trích xuất tên thực thể cụ thể: "
        "tên hệ thống, tên module, mã vận đơn, API path, tên quy trình nghiệp vụ. "
        "KHÔNG thêm thực thể không có trong email. JSON only."
    )
    user = f"""Trích xuất thực thể từ email (category: {category}):

{email_text[:1500]}

Trả về JSON:
{{
  "entities": [
    "<tên hệ thống>",
    "<tên module/service>",
    "<mã vận đơn nếu có>",
    "<API endpoint nếu có>",
    "<tên quy trình nghiệp vụ>"
  ]
}}

Chỉ bao gồm tên CÓ TRONG email. Tối đa 10 entities."""

    raw    = _llm_invoke(llm, system, user)
    data   = _parse_json(raw, {"entities": []})
    result = data.get("entities", [])
    if not isinstance(result, list):
        result = []
    return [str(e).strip() for e in result if str(e).strip()][:10]


def _build_coordinator_context(
    raw_email: str,
    category:  str,
    entities:  list[str],
) -> dict[str, Any]:
    """
    Query all 3 KB collections with email + entity queries.
    Return coordinator_context dict with business/technical/source_code contexts.
    """
    queries = [raw_email[:300]] + [e for e in entities[:4] if e]

    biz_chunks:  list[dict] = []
    tech_chunks: list[dict] = []
    code_chunks: list[dict] = []

    seen_biz:  set[str] = set()
    seen_tech: set[str] = set()
    seen_code: set[str] = set()

    for q in queries[:3]:
        for r in _kb_search_raw(q, "business_collection", n=4):
            content = r.get("content", r.get("page_content", ""))
            key = content[:80]
            if key not in seen_biz:
                seen_biz.add(key)
                biz_chunks.append(r)
        for r in _kb_search_raw(q, "technical_collection", n=4):
            content = r.get("content", r.get("page_content", ""))
            key = content[:80]
            if key not in seen_tech:
                seen_tech.add(key)
                tech_chunks.append(r)
        for r in _kb_search_raw(q, "source_code_collection", n=3):
            content = r.get("content", r.get("page_content", ""))
            key = content[:80]
            if key not in seen_code:
                seen_code.add(key)
                code_chunks.append(r)

    def _fmt(chunks: list[dict], max_chars: int = 3000) -> str:
        parts = []
        total = 0
        for i, r in enumerate(chunks):
            text = r.get("content", r.get("page_content", ""))[:600]
            if total + len(text) > max_chars:
                break
            parts.append(f"[{i+1}] {text}")
            total += len(text)
        return "\n\n".join(parts) if parts else "(Không tìm thấy ngữ cảnh)"

    return {
        "email":                raw_email,
        "category":             category,
        "business_context":     _fmt(biz_chunks),
        "technical_context":    _fmt(tech_chunks),
        "source_code_context":  _fmt(code_chunks),
    }


def _identify_known_objects(entities: list[str], ctx: dict[str, Any]) -> list[str]:
    """Return entities that appear (case-insensitive) in any KB context text."""
    all_text = (
        ctx.get("business_context", "") + " " +
        ctx.get("technical_context", "") + " " +
        ctx.get("source_code_context", "")
    ).lower()
    return [e for e in entities if e.lower() in all_text]


def _schedule_agents(category: str, scope_status: str) -> dict[str, bool]:
    """Rule-based agent scheduling by email category."""
    _SCHEDULE: dict[str, dict[str, bool]] = {
        "feature_request":       {"business": True,  "support": False, "technical": True},
        "bug_report":            {"business": True,  "support": True,  "technical": True},
        "support_request":       {"business": True,  "support": True,  "technical": False},
        "architecture_review":   {"business": True,  "support": False, "technical": True},
        "investigation_request": {"business": True,  "support": True,  "technical": True},
        "general_question":      {"business": True,  "support": False, "technical": False},
    }
    # OUT_OF_SCOPE: all False (coordinator will route to human_review instead)
    if scope_status == "OUT_OF_SCOPE":
        return {"business": False, "support": False, "technical": False}
    return dict(_SCHEDULE.get(category, {"business": True, "support": True, "technical": True}))


# =============================================================================
# COORDINATOR VALIDATE — PRIVATE HELPERS
# =============================================================================

def _extract_proper_nouns(text: str) -> list[str]:
    """Extract CamelCase identifiers, file paths, API paths, and service-suffix names."""
    found: list[str] = []
    # CamelCase (e.g., OrderProcessingService)
    found += re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b', text)
    # File paths (.py, .ts, .js, .go, etc.)
    found += re.findall(r'\b[\w./\-]+\.(?:py|ts|tsx|js|jsx|java|go|rb|sql|vue)\b', text)
    # REST API paths (GET /orders, POST /api/...)
    found += re.findall(r'(?:GET|POST|PUT|DELETE|PATCH)\s+/[\w/{}.?=&-]+', text)
    # Service/module suffix names (lowercase-start, e.g., orderService, shippingModule)
    found += re.findall(
        r'\b[a-z][a-zA-Z0-9]*(?:Service|Module|Handler|Manager|Controller|Repository|Processor|Adapter)\b',
        text,
    )
    return list(set(found))


def _verify_claims(claims: list[str], all_ctx_text: str) -> tuple[list[str], list[str]]:
    """Split claims into (verified, unknown) by case-insensitive substring match."""
    ctx_lower = all_ctx_text.lower()
    verified, unknown = [], []
    for claim in claims:
        if claim and claim.lower() in ctx_lower:
            verified.append(claim)
        elif claim:
            unknown.append(claim)
    return verified, unknown


def _verify_root_cause(
    rc: dict[str, Any],
    all_ctx_text: str,
    known_objects: list[str],
) -> bool:
    """
    A root cause is verified if every proper noun it contains can be found in either
    coordinator_context or known_objects. If there are no proper nouns, treat as verified.
    """
    cause_text = rc.get("cause", "") + " " + rc.get("fix_suggestion", "")
    proper_nouns = _extract_proper_nouns(cause_text)

    if not proper_nouns:
        return True  # No specific technical claims → accept (may be high-level)

    ctx_lower = all_ctx_text.lower()
    known_lower = {o.lower() for o in known_objects}

    unverified = [
        noun for noun in proper_nouns
        if noun.lower() not in ctx_lower and noun.lower() not in known_lower
    ]
    return len(unverified) == 0


def _generate_human_questions(
    llm,
    unknown_objects: list[str],
    unknown_claims:  list[str],
    candidates:      list[dict],
    ctx:             dict[str, Any],
) -> list[str]:
    """Generate targeted questions about unknowns. ONLY called from Coordinator_Validate."""
    topic = ctx.get("category", "")
    email_snippet = ctx.get("email", "")[:400]
    known_str   = ", ".join(ctx.get("known_objects", [])[:10]) or "chưa xác định"
    unknown_str = ", ".join((unknown_objects + unknown_claims)[:10]) or "không có"
    rc_str = "; ".join(rc.get("cause", "")[:80] for rc in candidates[:3]) or "chưa có"

    system = (
        "Bạn là Investigation Coordinator. Sinh câu hỏi chính xác cho chuyên gia người dùng "
        "để xác minh thông tin KHÔNG tìm thấy trong Knowledge Base. "
        "Câu hỏi phải cụ thể, không chứa raw category code (bug_report, feature_request...). "
        "Chỉ trả về JSON."
    )
    user = f"""Sinh câu hỏi cho chuyên gia để xác minh thông tin chưa rõ:

Email (tóm tắt): {email_snippet}

Đã biết trong KB: {known_str}
Chưa xác minh được: {unknown_str}

Candidate root causes (chưa verify): {rc_str}

Trả về JSON:
{{
  "questions": [
    "<câu hỏi cụ thể 1 — hỏi về thực thể chưa xác minh>",
    "<câu hỏi cụ thể 2>",
    "<câu hỏi cụ thể 3>"
  ]
}}

Yêu cầu:
- Tối đa 5 câu hỏi
- Không đề cập 'bug_report', 'feature_request' hay category code khác
- Hỏi về hệ thống, module, quy trình THỰC TẾ"""

    raw  = _llm_invoke(llm, system, user)
    data = _parse_json(raw, {"questions": []})
    qs   = data.get("questions", [])
    if not isinstance(qs, list):
        qs = []
    return [str(q).strip() for q in qs if str(q).strip()][:5]


# =============================================================================
# NODE 1 — INVESTIGATION COORDINATOR (INITIALIZE)
# =============================================================================

@traceable(name="Investigation_Coordinator_Init", tags=["coordinator", "init"])
def investigation_coordinator_init(state: InvestigationState) -> dict:
    """
    Coordinator initialization phase. Single node; 5 internal steps:
      1. Email classification (heuristic → LLM fallback)
      2. Entity extraction (LLM, intake model)
      3. KB retrieval from all 3 collections, multi-query, deduped
      4. Knowledge boundary: known_objects, unknown_objects, scope_status
      5. Agent scheduling based on category + scope
    Sets coordinator_context — unified read-only context for all downstream agents.
    """
    t0  = time.perf_counter()
    raw = (state.get("email_body") or state.get("raw_email") or "").strip()

    if not raw:
        reason = "Email đầu vào rỗng — không thể điều tra"
        return {
            "scope_status":    "OUT_OF_SCOPE",
            "boundary_reason": reason,
            "human_questions": ["Email đầu vào rỗng. Vui lòng cung cấp nội dung email cụ thể."],
            "agent_schedule":  {"business": False, "support": False, "technical": False},
            "coordinator_context": {"email": "", "category": "unknown", "business_context": "",
                                    "technical_context": "", "source_code_context": "",
                                    "known_objects": [], "unknown_objects": [], "scope_status": "OUT_OF_SCOPE"},
            "coordinator_iteration":      0,
            "candidate_root_causes":      [],
            "verified_root_causes":       [],
            "coordinator_validation_log": [],
            "coordinator_feedback":       "",
            "investigation_logs": [f"[Coordinator:Init] {reason}"],
        }

    logs = _append_log(state, "[Coordinator:Init] Bắt đầu khởi tạo điều tra")
    llm_intake = LLMRouter.get("intake")

    # Step 1: Classify
    category, confidence, reasoning = _classify_email(llm_intake, raw)
    logs.append(f"[Coordinator:Init] category={category} confidence={confidence:.2f}")

    # Step 2: Extract entities
    entities = _extract_entities(llm_intake, raw, category)
    logs.append(f"[Coordinator:Init] entities ({len(entities)}): {entities[:6]}")

    # Step 3: Build KB context (all 3 collections)
    ctx = _build_coordinator_context(raw, category, entities)

    # Step 4: Boundary check
    known   = _identify_known_objects(entities, ctx)
    unknown = [e for e in entities if e not in known]

    total     = len(entities)
    known_pct = (len(known) / total * 100) if total > 0 else 100.0
    if total == 0 or known_pct >= 70:
        scope = "IN_SCOPE"
    elif known_pct >= 30:
        scope = "PARTIAL"
    else:
        scope = "OUT_OF_SCOPE"

    boundary_reason = (
        f"{len(known)}/{total} thực thể tìm thấy trong KB ({known_pct:.0f}%) → {scope}"
    )
    ctx["known_objects"]   = known
    ctx["unknown_objects"] = unknown
    ctx["scope_status"]    = scope

    # Step 5: Schedule agents
    schedule = _schedule_agents(category, scope)

    inv_id  = f"INV-{uuid.uuid4().hex[:8].upper()}"
    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Coordinator:Init] id={inv_id} scope={scope} known={len(known)} "
        f"schedule={schedule} ({elapsed:.2f}s)"
    )

    return {
        "investigation_id":           inv_id,
        "email_category":             category,
        "classification_confidence":  confidence,
        "classification_reasoning":   reasoning,
        "known_objects":              known,
        "unknown_objects":            unknown,
        "scope_status":               scope,
        "boundary_reason":            boundary_reason,
        "agent_schedule":             schedule,
        "coordinator_context":        ctx,
        "coordinator_iteration":      0,
        "candidate_root_causes":      [],
        "verified_root_causes":       [],
        "human_questions":            [],
        "coordinator_validation_log": [],
        "coordinator_feedback":       "",
        "investigation_logs":         logs,
        "execution_times":            _update_times(state, "Coordinator_Init", elapsed),
        "metadata": {
            **(state.get("metadata") or {}),
            "investigation_id": inv_id,
            "category": category,
            "scope": scope,
        },
    }


# =============================================================================
# NODE 2 — BUSINESS ANALYST
# =============================================================================

@traceable(name="Business_Analyst", tags=["coordinator", "analyst"])
def business_analyst(state: InvestigationState) -> dict:
    """
    Phân tích business impact — reads coordinator_context only, no self-retrieval.
    Skipped automatically when agent_schedule["business"] = False.
    """
    if not (state.get("agent_schedule") or {}).get("business", True):
        return {}

    t0   = time.perf_counter()
    logs = _append_log(state, "[Business_Analyst] Phân tích business impact")

    ctx      = state.get("coordinator_context") or {}
    body     = ctx.get("email", state.get("raw_email", ""))
    category = state.get("email_category", "")
    feedback = state.get("coordinator_feedback", "")
    biz_ctx  = ctx.get("business_context", "(không có ngữ cảnh)")

    fb_block = f"\nCoordinator feedback từ vòng trước:\n{feedback}\n" if feedback else ""

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Business Analyst chuyên nghiệp cho hệ thống Gift-Shop POS. "
        "Phân tích tác động business DỰA TRÊN ngữ cảnh được cung cấp. "
        "KHÔNG bịa đặt tên module, service, hay workflow không có trong ngữ cảnh. "
        "Nếu không có thông tin → ghi 'Không xác định được'. JSON only."
    )
    user = f"""Phân tích business impact:

Email (category: {category}):
{body[:2000]}
{fb_block}
Ngữ cảnh từ Knowledge Base (business):
{biz_ctx[:2000]}

Trả về JSON:
{{
  "findings": [
    {{"area": "<khu vực có trong ngữ cảnh>", "description": "<phát hiện>", "severity": "<low|medium|high|critical>"}}
  ],
  "risks": [{{"risk": "<rủi ro>", "impact": "<tác động>", "probability": "<low|medium|high>"}}],
  "recommendations": ["<khuyến nghị từ KB>"],
  "business_impact_summary": "<tóm tắt tác động>",
  "user_impact": "<tác động người dùng>",
  "confidence": <0.0-1.0>
}}

Quan trọng: chỉ đề cập module/workflow có trong Knowledge Base bên trên."""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "findings": [{"area": "Không xác định", "description": "Không parse được output", "severity": "medium"}],
        "risks": [],
        "recommendations": [],
        "business_impact_summary": "Cần phân tích thêm",
        "user_impact": "Chưa xác định",
        "confidence": 0.5,
    })

    elapsed = time.perf_counter() - t0
    logs.append(f"[Business_Analyst] findings={len(result.get('findings', []))} ({elapsed:.2f}s)")

    return {
        "business_analyst_output": result,
        "investigation_logs":      logs,
        "execution_times":         _update_times(state, "Business_Analyst", elapsed),
    }


# =============================================================================
# NODE 3 — SUPPORT ANALYST
# =============================================================================

@traceable(name="Support_Analyst", tags=["coordinator", "analyst"])
def support_analyst(state: InvestigationState) -> dict:
    """
    Phân tích user issue, reproduction steps, severity — reads coordinator_context only.
    Skipped when agent_schedule["support"] = False.
    """
    if not (state.get("agent_schedule") or {}).get("support", True):
        return {}

    t0   = time.perf_counter()
    logs = _append_log(state, "[Support_Analyst] Phân tích user issue")

    ctx     = state.get("coordinator_context") or {}
    body    = ctx.get("email", state.get("raw_email", ""))
    biz_ctx = ctx.get("business_context", "(không có)")
    feedback = state.get("coordinator_feedback", "")
    fb_block = f"\nCoordinator feedback:\n{feedback}\n" if feedback else ""

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Support Analyst cho hệ thống Gift-Shop POS. "
        "Phân tích vấn đề người dùng từ email và Knowledge Base được cung cấp. "
        "KHÔNG bịa thêm thông tin không có trong email hoặc ngữ cảnh. JSON only."
    )
    user = f"""Phân tích user issue:

Email:
{body[:2000]}
{fb_block}
Ngữ cảnh KB (business):
{biz_ctx[:1200]}

Trả về JSON:
{{
  "issue_description": "<mô tả vấn đề rõ ràng từ email>",
  "reproduction_steps": ["<bước 1>", "<bước 2>"],
  "severity": "<low|medium|high|critical>",
  "affected_users": "<ước lượng từ email hoặc 'Không xác định được'>",
  "workaround": "<giải pháp tạm thời từ KB, hoặc null>",
  "error_messages": ["<thông báo lỗi từ email nếu có>"],
  "confidence": <0.0-1.0>
}}"""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "issue_description":  "Không parse được mô tả",
        "reproduction_steps": [],
        "severity":           "medium",
        "affected_users":     "Không xác định được",
        "workaround":         None,
        "error_messages":     [],
        "confidence":         0.5,
    })

    elapsed = time.perf_counter() - t0
    logs.append(f"[Support_Analyst] severity={result.get('severity')} ({elapsed:.2f}s)")

    return {
        "support_analyst_output": result,
        "investigation_logs":     logs,
        "execution_times":        _update_times(state, "Support_Analyst", elapsed),
    }


# =============================================================================
# NODE 4 — TECHNICAL ANALYST
# =============================================================================

@traceable(name="Technical_Analyst", tags=["coordinator", "analyst"])
def technical_analyst(state: InvestigationState) -> dict:
    """
    Phân tích technical impact — reads coordinator_context only (source_code + technical KB).
    Must NOT claim files/functions not in coordinator_context.
    Skipped when agent_schedule["technical"] = False.
    """
    if not (state.get("agent_schedule") or {}).get("technical", True):
        return {}

    t0   = time.perf_counter()
    logs = _append_log(state, "[Technical_Analyst] Phân tích technical impact")

    ctx      = state.get("coordinator_context") or {}
    body     = ctx.get("email", state.get("raw_email", ""))
    code_ctx = ctx.get("source_code_context", "(không có)")
    tech_ctx = ctx.get("technical_context", "(không có)")
    feedback = state.get("coordinator_feedback", "")
    fb_block = (
        f"\nCoordinator feedback (tránh đặt tên không có trong context):\n{feedback}\n"
        if feedback else ""
    )

    # Hint analyst about already-known files + APIs
    known_objs = ctx.get("known_objects", [])
    known_files = [o for o in known_objs if any(ext in o for ext in [".py", ".ts", ".js", ".go", ".java", ".sql"])]
    known_apis  = [o for o in known_objs if re.match(r"(?:GET|POST|PUT|DELETE|PATCH)\s+/", o)]

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Technical Analyst cho Gift-Shop POS. "
        "Chỉ đề cập files, functions, APIs CÓ TRONG source_code_context hoặc technical_context. "
        "TUYỆT ĐỐI không bịa tên file/function/API không tồn tại. "
        "Nếu không tìm thấy → ghi 'Không xác định được từ KB'. JSON only."
    )
    user = f"""Phân tích technical impact:

Email:
{body[:1500]}
{fb_block}
Source Code Context:
{code_ctx[:2000]}

Technical Context:
{tech_ctx[:800]}

Files đã biết trong KB: {', '.join(known_files[:8]) or 'chưa xác định'}
APIs đã biết trong KB:  {', '.join(known_apis[:5]) or 'chưa xác định'}

Trả về JSON:
{{
  "code_impact": {{
    "affected_files":     ["<chỉ files có trong source_code_context>"],
    "affected_functions": ["<chỉ functions có trong code context>"],
    "change_complexity":  "<low|medium|high>",
    "description":        "<mô tả>"
  }},
  "arch_impact": {{
    "components_affected": ["<component từ technical_context>"],
    "description":         "<mô tả>"
  }},
  "perf_impact":     {{"risk_level": "<none|low|medium|high>",          "description": "<>"}},
  "security_impact": {{"risk_level": "<none|low|medium|high|critical>", "description": "<>"}},
  "confidence": <0.0-1.0>
}}"""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "code_impact":     {"affected_files": [], "affected_functions": [], "change_complexity": "medium", "description": "Không xác định"},
        "arch_impact":     {"components_affected": [], "description": "Không xác định"},
        "perf_impact":     {"risk_level": "low",  "description": ""},
        "security_impact": {"risk_level": "low",  "description": ""},
        "confidence":      0.5,
    })

    elapsed = time.perf_counter() - t0
    n_files = len((result.get("code_impact") or {}).get("affected_files", []))
    logs.append(f"[Technical_Analyst] affected_files={n_files} ({elapsed:.2f}s)")

    return {
        "technical_analyst_output": result,
        "investigation_logs":       logs,
        "execution_times":          _update_times(state, "Technical_Analyst", elapsed),
    }


# =============================================================================
# NODE 5 — EVIDENCE COLLECTOR
# =============================================================================

@traceable(name="Evidence_Collector", tags=["coordinator", "evidence"])
def evidence_collector(state: InvestigationState) -> dict:
    """
    Tổng hợp bằng chứng từ tất cả analyst outputs.
    Reads coordinator_context (for known_objects hint) — no self-retrieval.
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Evidence_Collector] Tổng hợp bằng chứng từ các analysts")

    ctx      = state.get("coordinator_context") or {}
    biz_out  = state.get("business_analyst_output")  or {}
    sup_out  = state.get("support_analyst_output")   or {}
    tech_out = state.get("technical_analyst_output") or {}

    analyst_data = "\n\n".join([
        _analyst_summary(biz_out,  "Business_Analyst"),
        _analyst_summary(sup_out,  "Support_Analyst"),
        _analyst_summary(tech_out, "Technical_Analyst"),
    ])
    known_str = ", ".join(ctx.get("known_objects", [])[:15]) or "chưa xác định"

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Evidence Collector. Tổng hợp bằng chứng TỪ ANALYST OUTPUT (không tự suy diễn). "
        "Không đưa vào evidence những module không có trong known_objects. JSON only."
    )
    user = f"""Tổng hợp bằng chứng:

{analyst_data[:3000]}

Objects đã xác nhận trong KB: {known_str}

Trả về JSON:
{{
  "evidence_list": [
    {{
      "id": "ev1",
      "source":      "<Business_Analyst|Support_Analyst|Technical_Analyst>",
      "description": "<mô tả cụ thể>",
      "confidence":  <0.0-1.0>,
      "type":        "<finding|risk|observation|data_point>",
      "analyst":     "<tên analyst>"
    }}
  ],
  "evidence_confidence": <0.0-1.0>,
  "evidence_summary":    "<tóm tắt>",
  "gaps":                ["<thông tin còn thiếu>"]
}}

Yêu cầu: tối thiểu 3 evidence items từ analyst output thực tế."""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "evidence_list": [{
            "id": "ev1", "source": "fallback",
            "description": "Không parse được evidence",
            "confidence": 0.3, "type": "observation", "analyst": "unknown",
        }],
        "evidence_confidence": 0.3,
        "evidence_summary":    "Tổng hợp thất bại",
        "gaps":                ["Cần điều tra thêm"],
    })

    ev_list = result.get("evidence_list", [])
    elapsed = time.perf_counter() - t0
    logs.append(f"[Evidence_Collector] count={len(ev_list)} ({elapsed:.2f}s)")

    return {
        "evidence_list":       ev_list,
        "evidence_count":      len(ev_list),
        "evidence_confidence": float(result.get("evidence_confidence", 0.5)),
        "investigation_logs":  logs,
        "execution_times":     _update_times(state, "Evidence_Collector", elapsed),
        "metadata": {
            **(state.get("metadata") or {}),
            "evidence_gaps":    result.get("gaps", []),
            "evidence_summary": result.get("evidence_summary", ""),
        },
    }


# =============================================================================
# NODE 6 — ROOT CAUSE ANALYZER (CANDIDATES ONLY)
# =============================================================================

@traceable(name="Root_Cause_Analyzer", tags=["coordinator", "root_cause"])
def root_cause_analyzer(state: InvestigationState) -> dict:
    """
    Sinh CANDIDATE root causes từ bằng chứng.
    Kết quả là unverified candidates — coordinator_validate sẽ xác minh và thăng cấp.
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Root_Cause_Analyzer] Sinh candidate root causes")

    ctx      = state.get("coordinator_context") or {}
    ev_list  = state.get("evidence_list")  or []
    biz_out  = state.get("business_analyst_output")  or {}
    tech_out = state.get("technical_analyst_output") or {}
    feedback = state.get("coordinator_feedback", "")

    ev_text = "\n".join(
        f"- [{e.get('id','?')}] {e.get('description','')} (conf={e.get('confidence',0):.1f})"
        for e in ev_list[:10]
    )
    known_str = ", ".join(ctx.get("known_objects", [])[:20]) or "chưa xác định"
    fb_block  = f"\nCoordinator feedback:\n{feedback}\n" if feedback else ""

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Root Cause Analyzer. Sinh CANDIDATE root causes từ bằng chứng. "
        "ĐÂY LÀ CANDIDATES — chưa được xác minh. "
        "Chỉ đề cập modules/files/functions CÓ TRONG known_objects hoặc bằng chứng. "
        "Nếu không xác định được → ghi 'Chưa xác định được' — KHÔNG bịa đặt. JSON only."
    )
    user = f"""Tổng hợp candidate root causes (chưa được xác minh):
{fb_block}
Bằng chứng:
{ev_text}

Business impact: {biz_out.get('business_impact_summary', 'N/A')}
Security risk:   {(tech_out.get('security_impact') or {}).get('risk_level', 'N/A')}

Objects đã xác nhận trong KB: {known_str}

Trả về JSON:
{{
  "candidate_root_causes": [
    {{
      "id":                  "rc1",
      "cause":               "<nguyên nhân — chỉ dùng object đã xác nhận>",
      "confidence":          <0.0-1.0>,
      "supporting_evidence": ["ev1"],
      "fix_suggestion":      "<đề xuất — chỉ dùng module/file đã xác nhận hoặc 'Chưa xác định'>",
      "priority":            "<immediate|high|medium|low>",
      "category":            "<code_bug|design_flaw|configuration|external|process>"
    }}
  ],
  "overall_confidence": <0.0-1.0>,
  "affected_modules":   ["<chỉ modules trong known_objects>"],
  "impact_analysis": {{
    "user_impact":      "<>",
    "business_impact":  "<>",
    "technical_impact": "<>",
    "severity_overall": "<low|medium|high|critical>"
  }}
}}"""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "candidate_root_causes": [{
            "id": "rc1", "cause": "Chưa xác định được",
            "confidence": 0.3, "fix_suggestion": "Cần điều tra thêm",
            "priority": "medium", "category": "unknown",
        }],
        "overall_confidence": 0.3,
        "affected_modules": [],
        "impact_analysis": {
            "user_impact": "N/A", "business_impact": "N/A",
            "technical_impact": "N/A", "severity_overall": "medium",
        },
    })

    candidates = result.get("candidate_root_causes", [])
    elapsed    = time.perf_counter() - t0
    logs.append(f"[Root_Cause_Analyzer] candidates={len(candidates)} ({elapsed:.2f}s)")

    return {
        "candidate_root_causes":  candidates,
        "root_cause_confidence":  float(result.get("overall_confidence", 0.5)),
        "affected_modules":       result.get("affected_modules", []),
        "impact_analysis":        result.get("impact_analysis", {}),
        "investigation_logs":     logs,
        "execution_times":        _update_times(state, "Root_Cause_Analyzer", elapsed),
    }


# =============================================================================
# NODE 7 — INVESTIGATION COORDINATOR (VALIDATE)
# =============================================================================

@traceable(name="Investigation_Coordinator_Validate", tags=["coordinator", "validate"])
def investigation_coordinator_validate(state: InvestigationState) -> dict:
    """
    Coordinator validation phase. Three internal steps:
      1. Extract all technical claims from analyst outputs
      2. Cross-validate claims against coordinator_context (KB cross-reference)
      3. Verify candidate root causes — promote verified ones

    Decision:
      APPROVED     → ≥1 verified root cause
      RERUN_AGENT  → too many unknown technical claims AND under iteration cap
      NEEDS_HUMAN  → no verifiable root causes (generates human_questions — ONLY node allowed)

    Increments coordinator_iteration each call.
    """
    t0        = time.perf_counter()
    iteration = state.get("coordinator_iteration", 0)
    logs      = _append_log(
        state,
        f"[Coordinator:Validate] Validating outputs (iteration={iteration})",
    )

    ctx = state.get("coordinator_context") or {}
    known_objects = list(ctx.get("known_objects") or [])

    all_ctx_text = " ".join([
        ctx.get("business_context",    ""),
        ctx.get("technical_context",   ""),
        ctx.get("source_code_context", ""),
    ])

    # ── 1. Extract claims ────────────────────────────────────────────────────
    tech_out  = state.get("technical_analyst_output") or {}
    biz_out   = state.get("business_analyst_output")  or {}

    code_impact      = tech_out.get("code_impact") or {}
    arch_impact      = tech_out.get("arch_impact") or {}
    claimed_files    = list(code_impact.get("affected_files",     []))
    claimed_fns      = list(code_impact.get("affected_functions", []))
    claimed_comps    = list(arch_impact.get("components_affected", []))
    claimed_biz_areas = [
        str(f.get("area", "")) for f in (biz_out.get("findings") or []) if f.get("area")
    ]

    technical_claims = claimed_files + claimed_fns + claimed_comps

    # ── 2. Cross-validate claims ─────────────────────────────────────────────
    _, unknown_technical = _verify_claims(technical_claims, all_ctx_text)
    _, unknown_biz       = _verify_claims(claimed_biz_areas, all_ctx_text)
    all_unknown_claims   = unknown_technical + unknown_biz

    # ── 3. Verify candidate root causes ──────────────────────────────────────
    candidates    = state.get("candidate_root_causes") or []
    verified_rcs: list[dict] = []
    for rc in candidates:
        if _verify_root_cause(rc, all_ctx_text, known_objects):
            verified_rcs.append(rc)

    # Log validation entry
    val_entry: dict[str, Any] = {
        "iteration":             iteration,
        "unknown_technical":     unknown_technical,
        "unknown_biz":           unknown_biz,
        "verified_rcs":          len(verified_rcs),
        "unverified_rcs":        len(candidates) - len(verified_rcs),
    }

    # ── 4. Update unknown objects ─────────────────────────────────────────────
    new_unknown = list(set(
        list(state.get("unknown_objects") or []) + all_unknown_claims
    ))

    # ── 5. Build coordinator feedback for re-run ──────────────────────────────
    feedback = ""
    if unknown_technical:
        bad_list = ", ".join(unknown_technical[:5])
        feedback = (
            f"Vòng trước bạn đề cập files/functions không tồn tại trong KB: {bad_list}. "
            "Lần này chỉ sử dụng files/functions có trong source_code_context hoặc technical_context. "
            "Nếu không tìm thấy → ghi 'Không xác định được từ KB'."
        )

    # ── 6. Decision ──────────────────────────────────────────────────────────
    decision     = "APPROVED"
    rerun_target = ""
    human_qs     = list(state.get("human_questions") or [])

    if verified_rcs:
        decision = "APPROVED"
        logs.append(f"[Coordinator:Validate] APPROVED — {len(verified_rcs)} verified root cause(s)")

    elif len(unknown_technical) > 3 and iteration < MAX_COORDINATOR_ITERATIONS:
        decision     = "RERUN_AGENT"
        rerun_target = "technical_analyst"
        logs.append(
            f"[Coordinator:Validate] RERUN_AGENT={rerun_target} "
            f"— {len(unknown_technical)} unknown technical claims"
        )

    else:
        decision = "NEEDS_HUMAN"
        llm      = LLMRouter.get("intake")
        human_qs = _generate_human_questions(
            llm,
            unknown_objects=new_unknown,
            unknown_claims=all_unknown_claims,
            candidates=candidates,
            ctx=ctx,
        )
        logs.append(
            f"[Coordinator:Validate] NEEDS_HUMAN — {len(human_qs)} questions generated"
        )

    elapsed  = time.perf_counter() - t0
    val_log  = list(state.get("coordinator_validation_log") or [])
    val_log.append(val_entry)

    logs.append(
        f"[Coordinator:Validate] decision={decision} iteration={iteration} ({elapsed:.2f}s)"
    )

    return {
        "verified_root_causes":       verified_rcs,
        "unknown_objects":            new_unknown,
        "validation_decision":        decision,
        "rerun_target":               rerun_target,
        "coordinator_feedback":       feedback,
        "human_questions":            human_qs,
        "coordinator_iteration":      iteration + 1,
        "coordinator_validation_log": val_log,
        "investigation_logs":         logs,
        "execution_times":            _update_times(state, "Coordinator_Validate", elapsed),
    }


# =============================================================================
# NODE 8 — GLOBAL REVIEWER (SCORING ONLY)
# =============================================================================

@traceable(name="Global_Reviewer", tags=["coordinator", "review"])
def global_reviewer(state: InvestigationState) -> dict:
    """
    Scores investigation quality on 3 dimensions only.
    DOES NOT: generate missing context, questions, evidence, or root causes.
    DOES NOT block the flow — always passes to Reporter.

    Scoring dimensions (total 100):
      completeness    (0-40): required sections present?
      writing_quality (0-30): professional Vietnamese, no raw JSON
      consistency     (0-30): no internal contradictions
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Global_Reviewer] Chấm điểm chất lượng điều tra")

    verified_rcs = state.get("verified_root_causes") or []
    ev_list      = state.get("evidence_list")         or []
    biz_out      = state.get("business_analyst_output")  or {}
    sup_out      = state.get("support_analyst_output")   or {}
    tech_out     = state.get("technical_analyst_output") or {}
    impact       = state.get("impact_analysis")          or {}
    affected     = state.get("affected_modules")         or []
    inv_id       = state.get("investigation_id", "?")

    rc_text = "\n".join(
        f"- [{r.get('id','?')}] {r.get('cause','')} (conf={r.get('confidence',0):.2f})"
        for r in verified_rcs[:5]
    )
    ev_text = "\n".join(
        f"- [{e.get('id','?')}] {e.get('description','')} (conf={e.get('confidence',0):.2f})"
        for e in ev_list[:8]
    )

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Global Reviewer — chỉ đánh giá CHẤT LƯỢNG của điều tra. "
        "KHÔNG sinh missing context. KHÔNG tạo câu hỏi. KHÔNG thêm root cause hay evidence. "
        "Chỉ chấm điểm 3 chiều: completeness, writing_quality, consistency. JSON only."
    )
    user = f"""Đánh giá chất lượng điều tra:

Investigation ID: {inv_id}

Verified Root Causes:
{rc_text or '(trống)'}

Evidence ({len(ev_list)} items):
{ev_text or '(trống)'}

Business Impact: {biz_out.get('business_impact_summary', 'N/A')}
User Issue:      {sup_out.get('issue_description', 'N/A')}
Impact Analysis: {_json.dumps(impact, ensure_ascii=False)[:400]}
Affected Modules: {', '.join(affected[:10]) or 'N/A'}

Trả về JSON (KHÔNG tạo thêm context, câu hỏi, hay root cause):
{{
  "score":                 <0-100>,
  "completeness_score":    <0-40>,
  "writing_quality_score": <0-30>,
  "consistency_score":     <0-30>,
  "review_notes":          "<nhận xét ngắn về chất lượng — 1-2 câu>"
}}

Giảm điểm chỉ khi: thiếu section bắt buộc | văn phong không chuyên nghiệp | mâu thuẫn nội tại."""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "score":                 60,
        "completeness_score":    25,
        "writing_quality_score": 20,
        "consistency_score":     15,
        "review_notes":          "Parse thất bại — điểm mặc định",
    })

    score   = max(0, min(100, int(result.get("score", 60))))
    elapsed = time.perf_counter() - t0
    logs.append(f"[Global_Reviewer] score={score} ({elapsed:.2f}s)")

    return {
        "review_score":       score,
        "review_notes":       str(result.get("review_notes", "")),
        "investigation_logs": logs,
        "execution_times":    _update_times(state, "Global_Reviewer", elapsed),
        "metadata": {
            **(state.get("metadata") or {}),
            "review_score":      score,
            "completeness":      result.get("completeness_score"),
            "writing_quality":   result.get("writing_quality_score"),
            "consistency":       result.get("consistency_score"),
        },
    }


# =============================================================================
# NODE 9 — REPORTER
# =============================================================================

@traceable(name="Reporter", tags=["coordinator", "report"])
def reporter(state: InvestigationState) -> dict:
    """
    Sinh final_report và email_draft từ verified state.
    Sử dụng verified_root_causes (đã được coordinator xác minh).
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Reporter] Sinh báo cáo điều tra cuối cùng")

    inv_id       = state.get("investigation_id", "?")
    category     = state.get("email_category", "?")
    verified_rcs = state.get("verified_root_causes") or []
    candidates   = state.get("candidate_root_causes") or []
    ev_list      = state.get("evidence_list")         or []
    impact       = state.get("impact_analysis")        or {}
    affected     = state.get("affected_modules")       or []
    rc_conf      = state.get("root_cause_confidence",  0.0)
    biz_out      = state.get("business_analyst_output")  or {}
    sup_out      = state.get("support_analyst_output")   or {}
    tech_out     = state.get("technical_analyst_output") or {}
    score        = state.get("review_score", 0)
    val_log      = state.get("coordinator_validation_log") or []
    unknown_objs = state.get("unknown_objects") or []

    rc_text = "\n".join(
        f"**[{r.get('id','?')}]** {r.get('cause','')}\n"
        f"  Confidence: {r.get('confidence',0):.0%} | Priority: {r.get('priority','')}\n"
        f"  Sửa đề xuất: {r.get('fix_suggestion','')}"
        for r in verified_rcs
    ) or "(Chưa xác minh được root cause cụ thể)"

    ev_text = "\n".join(
        f"- [{e.get('id','?')}] [{e.get('source','?')}] {e.get('description','')} "
        f"(conf={e.get('confidence',0):.0%})"
        for e in ev_list[:12]
    )

    biz_recs   = biz_out.get("recommendations", [])
    sec_risk   = (tech_out.get("security_impact") or {}).get("risk_level", "N/A")
    perf_risk  = (tech_out.get("perf_impact")     or {}).get("risk_level", "N/A")
    user_issue = sup_out.get("issue_description", "N/A")
    severity   = sup_out.get("severity", "medium")
    workaround = sup_out.get("workaround")

    # Note unknown objects in report for transparency
    unknown_note = ""
    if unknown_objs:
        unknown_note = (
            f"\n\n**⚠ Thực thể chưa xác minh được từ KB:** "
            f"{', '.join(unknown_objs[:8])}"
        )

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Technical Reporter cho hệ thống Gift-Shop AI. "
        "Sinh báo cáo điều tra chính xác, súc tích, không bịa đặt. "
        "Dựa chặt vào dữ liệu được cung cấp. JSON only."
    )
    user = f"""Sinh báo cáo điều tra hoàn chỉnh:

THÔNG TIN ĐIỀU TRA:
- ID: {inv_id} | Category: {category}
- Review Score: {score}/100 | RC Confidence: {rc_conf:.0%}
- Severity: {severity} | Affected modules: {', '.join(affected[:10]) or 'N/A'}
- Validation iterations: {len(val_log)}

VERIFIED ROOT CAUSES:
{rc_text}

EVIDENCE:
{ev_text}

CANDIDATE ROOT CAUSES (chưa xác minh, tham khảo thêm): {len(candidates)} items
USER ISSUE: {user_issue}
WORKAROUND: {workaround or 'Không có'}
SECURITY RISK: {sec_risk} | PERFORMANCE RISK: {perf_risk}
BUSINESS RECOMMENDATIONS: {'; '.join(biz_recs[:5])}
{unknown_note}

Trả về JSON:
{{
  "final_report": "<báo cáo markdown đầy đủ>",
  "email_draft":  "<email draft tiếng Việt chuyên nghiệp>"
}}

Báo cáo phải có đủ 7 sections:
1. Executive Summary
2. Root Cause (verified + chưa verify)
3. Evidence
4. Failure Chain
5. Impact Analysis (user + business + technical)
6. Recommendations (ưu tiên theo priority)
7. Unknowns & Open Questions (nếu có)"""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {"final_report": "", "email_draft": ""})

    final_report = result.get("final_report", "")
    email_draft  = result.get("email_draft", "")

    if not final_report or len(final_report) < 200:
        final_report = _build_fallback_report(
            state, inv_id, rc_text, ev_text, score, unknown_note
        )
    if not email_draft:
        email_draft = (
            f"Kính gửi,\n\nĐiều tra {inv_id} đã hoàn tất (score={score}/100).\n"
            "Vui lòng xem báo cáo đính kèm.\n\nTrân trọng,\nAI Investigation System"
        )

    elapsed = time.perf_counter() - t0
    logs.append(f"[Reporter] Báo cáo {len(final_report)} ký tự ({elapsed:.2f}s)")

    return {
        "final_report":       final_report,
        "email_draft":        email_draft,
        "investigation_logs": logs,
        "execution_times":    _update_times(state, "Reporter", elapsed),
    }


def _build_fallback_report(
    state:        InvestigationState,
    inv_id:       str,
    rc_text:      str,
    ev_text:      str,
    score:        int,
    unknown_note: str,
) -> str:
    """Fallback report built directly from state when LLM fails."""
    impact   = state.get("impact_analysis") or {}
    biz_out  = state.get("business_analyst_output") or {}
    biz_recs = biz_out.get("recommendations", [])
    rc_conf  = state.get("root_cause_confidence", 0.0)

    return f"""# Investigation Report — {inv_id}

**Review Score:** {score}/100 | **Root Cause Confidence:** {rc_conf:.0%}
{unknown_note}

## 1. Executive Summary
Điều tra hoàn tất với {len(state.get('verified_root_causes') or [])} verified root cause(s).

## 2. Root Cause (Verified)
{rc_text or '(Chưa xác minh được)'}

## 3. Evidence
{ev_text or '(Không có)'}

## 4. Failure Chain
{chr(10).join(f"- {rc.get('cause', 'N/A')}" for rc in (state.get('verified_root_causes') or [])[:3]) or 'Xem root causes bên trên'}

## 5. Impact Analysis
- **User Impact:** {impact.get('user_impact', 'N/A')}
- **Business Impact:** {impact.get('business_impact', 'N/A')}
- **Technical Impact:** {impact.get('technical_impact', 'N/A')}
- **Severity:** {impact.get('severity_overall', 'N/A')}

## 6. Recommendations
{chr(10).join(f'- {r}' for r in biz_recs[:5]) or '(Xem business_analyst_output)'}

## 7. Unknowns & Open Questions
{chr(10).join(f'- {q}' for q in (state.get('human_questions') or [])[:5]) or '(Không có)'}
"""


# =============================================================================
# NODE 10 — HUMAN REVIEW
# =============================================================================

@traceable(name="Human_Review", tags=["coordinator", "escalation"])
def human_review(state: InvestigationState) -> dict:
    """
    Escalation / human-input node. Package builder only — no LLM call.
    Contains human_questions generated by Coordinator_Validate (or Init for empty email).
    """
    t0          = time.perf_counter()
    inv_id      = state.get("investigation_id", "?")
    decision    = state.get("validation_decision", "NEEDS_HUMAN")
    scope       = state.get("scope_status",  "PARTIAL")
    iteration   = state.get("coordinator_iteration", 0)
    candidates  = state.get("candidate_root_causes") or []
    unknown_obs = state.get("unknown_objects")        or []
    human_qs    = state.get("human_questions")        or []
    ev_list     = state.get("evidence_list")          or []
    affected    = state.get("affected_modules")        or []
    val_log     = state.get("coordinator_validation_log") or []

    if scope == "OUT_OF_SCOPE":
        reason = f"Email nằm ngoài phạm vi hệ thống Gift-Shop (scope={scope})"
    elif not candidates:
        reason = "Không xác định được candidate root cause nào từ bằng chứng"
    else:
        reason = (
            f"Không xác minh được root cause sau {iteration} vòng coordinator validation "
            f"(decision={decision})"
        )

    package: dict[str, Any] = {
        "investigation_id":       inv_id,
        "escalation_reason":      reason,
        "scope_status":           scope,
        "validation_decision":    decision,
        "coordinator_iterations": iteration,
        "human_questions":        human_qs,
        "unknown_objects":        unknown_obs,
        "candidate_root_causes":  candidates,
        "evidence_count":         len(ev_list),
        "affected_modules":       affected,
        "validation_log":         val_log,
        "requires_human_action":  [
            "Trả lời các câu hỏi trong human_questions" if human_qs else None,
            "Xác minh các thực thể trong unknown_objects" if unknown_obs else None,
            "Kiểm tra các candidate root causes chưa được xác minh" if candidates else None,
        ],
    }
    package["requires_human_action"] = [a for a in package["requires_human_action"] if a]

    interim_report = f"""# [CẦN XEM XÉT THỦ CÔNG] Investigation — {inv_id}

## Lý do escalate
{reason}

## Câu hỏi cần trả lời
{chr(10).join(f'{i+1}. {q}' for i, q in enumerate(human_qs)) or '(Không có câu hỏi cụ thể)'}

## Thực thể chưa xác minh được
{chr(10).join(f'- {o}' for o in unknown_obs[:10]) or '(Không có)'}

## Candidate Root Causes (chưa được coordinator xác minh)
{chr(10).join(f'- [{r.get("id","?")}] {r.get("cause","")} (conf={r.get("confidence",0):.0%})' for r in candidates[:5]) or '(Không có)'}

*Tài liệu đầy đủ trong human_review_package.*
"""

    elapsed = time.perf_counter() - t0
    logs    = _append_log(state, f"[Human_Review] Package tạo thành công — {reason} ({elapsed:.2f}s)")

    return {
        "escalation_reason":    reason,
        "human_review_package": package,
        "final_report":         interim_report,
        "email_draft":          f"[CẦN XEM XÉT] Investigation {inv_id}: {reason}",
        "investigation_logs":   logs,
        "execution_times":      _update_times(state, "Human_Review", elapsed),
    }


# =============================================================================
# ROUTING FUNCTIONS
# =============================================================================

def _route_after_init(state: InvestigationState) -> str:
    """OUT_OF_SCOPE → Human_Review immediately. Otherwise → Business_Analyst."""
    if state.get("scope_status") == "OUT_OF_SCOPE":
        logger.info("Coordinator_Init → OUT_OF_SCOPE → Human_Review")
        return "Human_Review"
    logger.info("Coordinator_Init → %s → Business_Analyst", state.get("scope_status"))
    return "Business_Analyst"


def _route_after_coordinator_validate(state: InvestigationState) -> str:
    """
    NEEDS_HUMAN  → Human_Review
    RERUN_AGENT  → specific agent (iteration-capped)
    APPROVED / cap reached → Global_Reviewer
    """
    decision  = state.get("validation_decision", "APPROVED")
    rerun     = state.get("rerun_target", "")
    iteration = state.get("coordinator_iteration", 0)

    if decision == "NEEDS_HUMAN":
        logger.info("Coordinator_Validate → NEEDS_HUMAN → Human_Review")
        return "Human_Review"

    _NODE_MAP: dict[str, str] = {
        "business_analyst":   "Business_Analyst",
        "support_analyst":    "Support_Analyst",
        "technical_analyst":  "Technical_Analyst",
        "evidence_collector": "Evidence_Collector",
        "root_cause_analyzer": "Root_Cause_Analyzer",
    }
    if decision == "RERUN_AGENT" and iteration <= MAX_COORDINATOR_ITERATIONS and rerun in _NODE_MAP:
        target = _NODE_MAP[rerun]
        logger.info("Coordinator_Validate → RERUN_AGENT → %s (iter=%d)", target, iteration)
        return target

    logger.info(
        "Coordinator_Validate → APPROVED (or cap) → Global_Reviewer (iter=%d)", iteration
    )
    return "Global_Reviewer"


# =============================================================================
# GRAPH BUILDER
# =============================================================================

def build_investigation_graph() -> StateGraph:
    """
    Build the Coordinator-Centric Investigation Graph (uncompiled).

    Nodes: 10
        Coordinator_Init
        → Business_Analyst → Support_Analyst → Technical_Analyst
        → Evidence_Collector → Root_Cause_Analyzer
        → Coordinator_Validate
            ├─ NEEDS_HUMAN  → Human_Review → END
            ├─ RERUN_AGENT  → [target]  → … → Coordinator_Validate (loop)
            └─ APPROVED     → Global_Reviewer → Reporter → END
    """
    g = StateGraph(InvestigationState)

    # ── Register nodes ────────────────────────────────────────────────────────
    g.add_node("Coordinator_Init",     investigation_coordinator_init)
    g.add_node("Business_Analyst",     business_analyst)
    g.add_node("Support_Analyst",      support_analyst)
    g.add_node("Technical_Analyst",    technical_analyst)
    g.add_node("Evidence_Collector",   evidence_collector)
    g.add_node("Root_Cause_Analyzer",  root_cause_analyzer)
    g.add_node("Coordinator_Validate", investigation_coordinator_validate)
    g.add_node("Global_Reviewer",      global_reviewer)
    g.add_node("Reporter",             reporter)
    g.add_node("Human_Review",         human_review)

    # ── Entry ─────────────────────────────────────────────────────────────────
    g.add_edge(START, "Coordinator_Init")

    # ── After init: IN_SCOPE → analysts; OUT_OF_SCOPE → human ────────────────
    g.add_conditional_edges(
        "Coordinator_Init",
        _route_after_init,
        {"Business_Analyst": "Business_Analyst", "Human_Review": "Human_Review"},
    )

    # ── Sequential analyst pipeline ───────────────────────────────────────────
    g.add_edge("Business_Analyst",    "Support_Analyst")
    g.add_edge("Support_Analyst",     "Technical_Analyst")
    g.add_edge("Technical_Analyst",   "Evidence_Collector")
    g.add_edge("Evidence_Collector",  "Root_Cause_Analyzer")
    g.add_edge("Root_Cause_Analyzer", "Coordinator_Validate")

    # ── Coordinator validate → multi-way routing ──────────────────────────────
    g.add_conditional_edges(
        "Coordinator_Validate",
        _route_after_coordinator_validate,
        {
            "Business_Analyst":    "Business_Analyst",
            "Support_Analyst":     "Support_Analyst",
            "Technical_Analyst":   "Technical_Analyst",
            "Evidence_Collector":  "Evidence_Collector",
            "Root_Cause_Analyzer": "Root_Cause_Analyzer",
            "Global_Reviewer":     "Global_Reviewer",
            "Human_Review":        "Human_Review",
        },
    )

    # ── Final path ────────────────────────────────────────────────────────────
    g.add_edge("Global_Reviewer", "Reporter")

    # ── Terminal nodes ─────────────────────────────────────────────────────────
    g.add_edge("Reporter",     END)
    g.add_edge("Human_Review", END)

    return g


# ── Module-level compiled singleton ──────────────────────────────────────────
try:
    investigation_graph = build_investigation_graph().compile()
    logger.info(
        "investigation_graph compiled — 10 nodes, coordinator-centric, "
        "max_iterations=%d", MAX_COORDINATOR_ITERATIONS
    )
except Exception as _exc:
    logger.error("investigation_graph compile failed: %s", _exc)
    raise
