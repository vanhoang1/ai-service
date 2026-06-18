"""
agents/investigation_graph.py — Multi-Agent Investigation Platform.

Topology:
    START
      ↓
    Email_Classifier           (phân loại + confidence)
      ↓
    Investigation_Orchestrator (lập kế hoạch điều tra — không phân tích sâu)
      ↓
    Business_Analyst ──────────────────────────────────────┐
      ↓                                                     │
    Feature_Analyst                                         │ Sequential analyst layer
      ↓                                                     │ Mỗi analyst update phần state của mình
    Support_Analyst                                         │
      ↓                                                     │
    Technical_Analyst ────────────────────────────────────┘
      ↓
    Evidence_Collector         (tổng hợp + score bằng chứng từ 4 analysts)
      ↓
    Hypothesis_Generator       (sinh ≥3 giả thuyết)
      ↓
    Suspicion_Expander         (mở rộng sang dependency + risk map)
      ↓
    Root_Cause_Analyzer ◄──────────────────────────────────┐
      ↓                                                     │  retry loop (max 3)
    Global_Reviewer            (gatekeeper: PASS|RETRY|ESCALATE)  │
      ├── PASS     → Reporter → END                         │
      ├── RETRY    → Revision_Analyst ────────────────────┘
      └── ESCALATE → Human_Review → END

Scoring thresholds:
    PASS_SCORE     = 70    (minimum review score, 0-100 scale)
    ESCALATE_CONF  = 0.50  (minimum reviewer confidence on 0.0-1.0 scale; below → escalate)
    MAX_RETRIES    = 3     (Revision_Analyst attempts before Human_Review)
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

MAX_RETRIES      = 3     # Số lần Revision_Analyst tối đa trước khi escalate
PASS_SCORE       = 70    # Score tối thiểu để Global_Reviewer approve (0-100 scale)
ESCALATE_CONF    = 0.50  # Reviewer confidence tối thiểu (0.0-1.0 scale); thấp hơn → Human_Review
MIN_HYPOTHESES   = 3     # Hypothesis_Generator phải sinh tối thiểu số này


# =============================================================================
# SHARED UTILITIES
# =============================================================================

def _llm_invoke(llm, system: str, user: str) -> str:
    """Invoke LLM với system + user messages, trả về content string."""
    msgs = [SystemMessage(content=system), HumanMessage(content=user)]
    try:
        resp = llm.invoke(msgs)
        return resp.content if hasattr(resp, "content") else str(resp)
    except Exception as exc:
        logger.exception("LLM invoke thất bại: %s", exc)
        return ""


def _parse_json(text: str, fallback: dict) -> dict:
    """Parse JSON từ LLM output với nhiều fallback strategy."""
    if not text:
        return fallback
    # 1. Direct parse
    try:
        result = _json.loads(text)
        return result if isinstance(result, dict) else fallback
    except _json.JSONDecodeError:
        pass
    # 2. Extract from ```json ... ```
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if m:
        try:
            return _json.loads(m.group(1))
        except _json.JSONDecodeError:
            pass
    # 3. Largest {...} block
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return _json.loads(m.group(0))
        except _json.JSONDecodeError:
            pass
    logger.warning("JSON parse thất bại — dùng fallback")
    return fallback


def _parse_list(text: str, fallback: list) -> list:
    """Parse JSON array từ LLM output."""
    if not text:
        return fallback
    try:
        result = _json.loads(text)
        if isinstance(result, list):
            return result
        # LLM wrap array trong key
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
    """Search knowledge base, trả về context string."""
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
        logger.warning("KB search lỗi (%s): %s", collection, exc)
        return "(Knowledge base không khả dụng)"


def _append_log(state: InvestigationState, msg: str) -> list[str]:
    logs = list(state.get("investigation_logs") or [])
    logs.append(msg)
    return logs


def _update_times(state: InvestigationState, node: str, elapsed: float) -> dict[str, float]:
    times = dict(state.get("execution_times") or {})
    times[node] = round(elapsed, 3)
    return times


def _analyst_summary(output: dict | None, name: str) -> str:
    """Tóm tắt analyst output thành text để embed vào prompt của node khác."""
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
# NODE 1 — EMAIL CLASSIFIER
# =============================================================================

@traceable(name="Email_Classifier", tags=["investigation", "classifier"])
def email_classifier(state: InvestigationState) -> dict:
    """
    Phân loại email thành 6 categories.
    Input:  raw_email | (email_subject + email_sender + email_body)
    Output: email_category, classification_confidence, classification_reasoning
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Email_Classifier] Bắt đầu phân loại email")

    raw     = state.get("raw_email", "")
    subject = state.get("email_subject", "")
    sender  = state.get("email_sender", "")
    body    = state.get("email_body", "") or raw

    email_text = f"Subject: {subject}\nFrom: {sender}\n\n{body}".strip() or "(email rỗng)"

    llm = LLMRouter.get("intake")

    system = (
        "Bạn là Email Classifier chuyên nghiệp cho hệ thống Gift-Shop AI. "
        "Phân loại email theo đúng 1 trong 6 categories. "
        "Chỉ trả về JSON hợp lệ, không giải thích thêm."
    )
    user = f"""Phân loại email sau:

{email_text[:3000]}

Trả về JSON:
{{
  "category": "<feature_request|support_request|bug_report|architecture_review|investigation_request|general_question>",
  "confidence": <0.0-1.0>,
  "reasoning": "<lý do phân loại ngắn gọn, 1-2 câu>"
}}"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "category":  "investigation_request",
        "confidence": 0.5,
        "reasoning": "[fallback] Không parse được LLM output",
    })

    category   = str(result.get("category", "investigation_request"))
    confidence = float(result.get("confidence", 0.5))
    reasoning  = str(result.get("reasoning", ""))

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Email_Classifier] category={category} confidence={confidence:.2f} "
        f"({elapsed:.2f}s)"
    )

    return {
        "email_category":            category,
        "classification_confidence": confidence,
        "classification_reasoning":  reasoning,
        "investigation_logs":        logs,
        "execution_times":           _update_times(state, "Email_Classifier", elapsed),
    }


# =============================================================================
# NODE 2 — INVESTIGATION ORCHESTRATOR
# =============================================================================

@traceable(name="Investigation_Orchestrator", tags=["investigation", "orchestrator"])
def investigation_orchestrator(state: InvestigationState) -> dict:
    """
    Sinh Investigation Plan — không phân tích sâu, chỉ lập kế hoạch.
    Input:  email_category, classification_reasoning, raw_email
    Output: investigation_id, objectives, areas_to_investigate, analysts_required, estimated_risk
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Investigation_Orchestrator] Lập kế hoạch điều tra")

    category  = state.get("email_category", "investigation_request")
    reasoning = state.get("classification_reasoning", "")
    body      = state.get("email_body", "") or state.get("raw_email", "")
    inv_id    = f"INV-{uuid.uuid4().hex[:8].upper()}"

    llm = LLMRouter.get("intake")

    system = (
        "Bạn là Investigation Orchestrator cho hệ thống Gift-Shop AI. "
        "Nhiệm vụ: lập kế hoạch điều tra chi tiết — KHÔNG phân tích sâu. "
        "Xác định mục tiêu, khu vực cần điều tra, và analysts cần thiết. "
        "Chỉ trả về JSON hợp lệ."
    )
    user = f"""Lập kế hoạch điều tra:

Email category: {category}
Phân tích sơ bộ: {reasoning}
Nội dung email:
{body[:2000]}

Trả về JSON:
{{
  "objectives": ["<mục tiêu 1>", "<mục tiêu 2>", "<mục tiêu 3>"],
  "areas_to_investigate": ["<khu vực 1>", "<khu vực 2>", ...],
  "analysts_required": ["business", "feature", "support", "technical"],
  "estimated_risk": "<low|medium|high|critical>",
  "investigation_summary": "<tóm tắt 1-2 câu về cuộc điều tra>"
}}

Lưu ý: analysts_required phải là subset của ["business","feature","support","technical"].
Với investigation_request hoặc bug_report → luôn bao gồm "technical"."""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "objectives":            ["Điều tra vấn đề được báo cáo", "Xác định root cause"],
        "areas_to_investigate":  ["business_impact", "technical_impact"],
        "analysts_required":     ["business", "feature", "support", "technical"],
        "estimated_risk":        "medium",
        "investigation_summary": "Điều tra tiêu chuẩn",
    })

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Investigation_Orchestrator] id={inv_id} risk={result.get('estimated_risk')} "
        f"analysts={result.get('analysts_required')} ({elapsed:.2f}s)"
    )

    return {
        "investigation_id":     inv_id,
        "objectives":           result.get("objectives", []),
        "areas_to_investigate": result.get("areas_to_investigate", []),
        "analysts_required":    result.get("analysts_required", ["business", "technical"]),
        "estimated_risk":       result.get("estimated_risk", "medium"),
        "investigation_logs":   logs,
        "execution_times":      _update_times(state, "Investigation_Orchestrator", elapsed),
        "metadata": {
            **(state.get("metadata") or {}),
            "investigation_id":      inv_id,
            "investigation_summary": result.get("investigation_summary", ""),
        },
    }


# =============================================================================
# NODE 3 — BUSINESS ANALYST
# =============================================================================

@traceable(name="Business_Analyst", tags=["investigation", "analyst"])
def business_analyst(state: InvestigationState) -> dict:
    """
    Phân tích business impact, user impact, process impact, revenue impact.
    Sử dụng KB business_collection để lấy ngữ cảnh.
    Output: business_analyst_output {findings, risks, recommendations, confidence}
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Business_Analyst] Phân tích business impact")

    body       = state.get("email_body", "") or state.get("raw_email", "")
    objectives = state.get("objectives", [])
    risk_level = state.get("estimated_risk", "medium")

    query   = f"business impact process workflow user impact: {body[:500]}"
    kb_ctx  = _kb_search(query, collection="business_collection", n=5)

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Business Analyst chuyên nghiệp trong hệ thống Gift-Shop POS. "
        "Phân tích tác động đến business, quy trình, người dùng, và doanh thu. "
        "Dựa trên ngữ cảnh từ knowledge base để đưa ra phân tích chính xác. "
        "Chỉ trả về JSON hợp lệ."
    )
    user = f"""Phân tích business impact cho vấn đề sau:

Mục tiêu điều tra: {', '.join(objectives)}
Estimated risk: {risk_level}

Email / Báo cáo:
{body[:2000]}

Ngữ cảnh từ Knowledge Base (business):
{kb_ctx[:1500]}

Trả về JSON:
{{
  "findings": [
    {{"area": "<khu vực>", "description": "<phát hiện>", "severity": "<low|medium|high|critical>"}}
  ],
  "risks": [
    {{"risk": "<rủi ro>", "impact": "<tác động>", "probability": "<low|medium|high>"}}
  ],
  "recommendations": [
    "<khuyến nghị 1>", "<khuyến nghị 2>"
  ],
  "business_impact_summary": "<tóm tắt tác động>",
  "revenue_impact": "<ước lượng tác động doanh thu nếu có>",
  "user_impact": "<tác động đến người dùng>",
  "confidence": <0.0-1.0>
}}"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "findings":                [{"area": "unknown", "description": "Không parse được", "severity": "medium"}],
        "risks":                   [],
        "recommendations":         [],
        "business_impact_summary": "Cần phân tích thêm",
        "revenue_impact":          "Chưa xác định",
        "user_impact":             "Chưa xác định",
        "confidence":              0.5,
    })

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Business_Analyst] findings={len(result.get('findings', []))} "
        f"confidence={result.get('confidence', 0)} ({elapsed:.2f}s)"
    )

    return {
        "business_analyst_output": result,
        "investigation_logs":      logs,
        "execution_times":         _update_times(state, "Business_Analyst", elapsed),
    }


# =============================================================================
# NODE 4 — FEATURE ANALYST
# =============================================================================

@traceable(name="Feature_Analyst", tags=["investigation", "analyst"])
def feature_analyst(state: InvestigationState) -> dict:
    """
    Phân tích feature scope, affected modules, API changes, database changes, design proposal.
    Sử dụng cả 2 KB collections.
    Output: feature_analyst_output {scope, modules, api_changes, db_changes, design_proposal}
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Feature_Analyst] Phân tích feature scope và modules")

    body       = state.get("email_body", "") or state.get("raw_email", "")
    objectives = state.get("objectives", [])

    biz_ctx  = _kb_search(f"feature module API design: {body[:400]}", "business_collection", n=4)
    code_ctx = _kb_search(f"module API function implementation: {body[:400]}", "source_code_collection", n=4)

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Feature Analyst cho hệ thống Gift-Shop POS. "
        "Phân tích phạm vi tính năng, các module bị ảnh hưởng, thay đổi API/Database, đề xuất thiết kế. "
        "Chỉ trả về JSON hợp lệ."
    )
    user = f"""Phân tích feature scope:

Mục tiêu điều tra: {', '.join(objectives)}

Email / Báo cáo:
{body[:2000]}

Ngữ cảnh Business:
{biz_ctx[:800]}

Ngữ cảnh Source Code:
{code_ctx[:800]}

Trả về JSON:
{{
  "scope": "<mô tả phạm vi tính năng>",
  "affected_modules": ["<module 1>", "<module 2>"],
  "api_changes": [
    {{"endpoint": "<endpoint>", "change_type": "<add|modify|remove>", "description": "<mô tả>"}}
  ],
  "db_changes": [
    {{"table": "<table>", "change_type": "<add|modify|remove>", "description": "<mô tả>"}}
  ],
  "design_proposal": "<đề xuất thiết kế ngắn gọn>",
  "complexity": "<low|medium|high>",
  "estimated_effort": "<ước lượng công sức>",
  "confidence": <0.0-1.0>
}}"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "scope":            "Chưa xác định",
        "affected_modules": [],
        "api_changes":      [],
        "db_changes":       [],
        "design_proposal":  "Cần phân tích thêm",
        "complexity":       "medium",
        "estimated_effort": "Chưa ước lượng",
        "confidence":       0.5,
    })

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Feature_Analyst] modules={result.get('affected_modules')} "
        f"complexity={result.get('complexity')} ({elapsed:.2f}s)"
    )

    return {
        "feature_analyst_output": result,
        "investigation_logs":     logs,
        "execution_times":        _update_times(state, "Feature_Analyst", elapsed),
    }


# =============================================================================
# NODE 5 — SUPPORT ANALYST
# =============================================================================

@traceable(name="Support_Analyst", tags=["investigation", "analyst"])
def support_analyst(state: InvestigationState) -> dict:
    """
    Phân tích user issue, reproduction steps, severity, workaround.
    Output: support_analyst_output {issue, reproduction_steps, severity, workaround}
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Support_Analyst] Phân tích user issue")

    body    = state.get("email_body", "") or state.get("raw_email", "")
    kb_ctx  = _kb_search(f"user issue error workaround: {body[:400]}", "business_collection", n=4)

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Support Analyst cho hệ thống Gift-Shop POS. "
        "Phân tích vấn đề của người dùng: mô tả issue, bước tái hiện, mức độ nghiêm trọng, giải pháp tạm thời. "
        "Chỉ trả về JSON hợp lệ."
    )
    user = f"""Phân tích user issue:

Email / Báo cáo:
{body[:2000]}

Ngữ cảnh từ Knowledge Base:
{kb_ctx[:1200]}

Trả về JSON:
{{
  "issue_description": "<mô tả vấn đề rõ ràng>",
  "reproduction_steps": ["<bước 1>", "<bước 2>", ...],
  "severity": "<low|medium|high|critical>",
  "affected_users": "<ước lượng số người dùng bị ảnh hưởng>",
  "workaround": "<giải pháp tạm thời nếu có, hoặc null>",
  "error_messages": ["<thông báo lỗi nếu có>"],
  "environment_info": "<thông tin môi trường nếu có>",
  "confidence": <0.0-1.0>
}}"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "issue_description":  "Không parse được mô tả",
        "reproduction_steps": [],
        "severity":           "medium",
        "affected_users":     "Chưa xác định",
        "workaround":         None,
        "error_messages":     [],
        "environment_info":   "",
        "confidence":         0.5,
    })

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Support_Analyst] severity={result.get('severity')} "
        f"confidence={result.get('confidence', 0)} ({elapsed:.2f}s)"
    )

    return {
        "support_analyst_output": result,
        "investigation_logs":     logs,
        "execution_times":        _update_times(state, "Support_Analyst", elapsed),
    }


# =============================================================================
# NODE 6 — TECHNICAL ANALYST
# =============================================================================

@traceable(name="Technical_Analyst", tags=["investigation", "analyst"])
def technical_analyst(state: InvestigationState) -> dict:
    """
    Phân tích code impact, architecture impact, performance impact, security impact.
    Sử dụng source_code_collection để lấy ngữ cảnh code thực tế.
    Output: technical_analyst_output {code_impact, arch_impact, perf_impact, security_impact}
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Technical_Analyst] Phân tích code và architecture")

    body       = state.get("email_body", "") or state.get("raw_email", "")
    objectives = state.get("objectives", [])
    biz_out    = state.get("business_analyst_output", {})
    feat_out   = state.get("feature_analyst_output", {})

    modules    = feat_out.get("affected_modules", [])
    query      = f"code implementation function module {' '.join(modules)} {body[:300]}"
    code_ctx   = _kb_search(query, "source_code_collection", n=6)

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Technical Analyst chuyên về code review và architecture analysis cho Gift-Shop POS. "
        "Phân tích tác động kỹ thuật: code, architecture, performance, security. "
        "Dựa vào ngữ cảnh source code thực tế. Chỉ trả về JSON hợp lệ."
    )
    user = f"""Phân tích technical impact:

Mục tiêu điều tra: {', '.join(objectives)}
Modules nghi ngờ bị ảnh hưởng: {', '.join(modules) or 'chưa xác định'}

Email / Báo cáo:
{body[:1500]}

Source Code Context:
{code_ctx[:1500]}

Trả về JSON:
{{
  "code_impact": {{
    "affected_files": ["<file 1>", "<file 2>"],
    "affected_functions": ["<function 1>"],
    "change_complexity": "<low|medium|high>",
    "description": "<mô tả tác động code>"
  }},
  "arch_impact": {{
    "components_affected": ["<component>"],
    "integration_points": ["<điểm tích hợp>"],
    "description": "<tác động architecture>"
  }},
  "perf_impact": {{
    "risk_level": "<none|low|medium|high>",
    "bottlenecks": ["<bottleneck nếu có>"],
    "description": "<mô tả>"
  }},
  "security_impact": {{
    "risk_level": "<none|low|medium|high|critical>",
    "vulnerabilities": ["<lỗ hổng tiềm ẩn nếu có>"],
    "description": "<mô tả>"
  }},
  "technical_debt": "<đánh giá technical debt>",
  "testing_required": ["<loại test cần thiết>"],
  "confidence": <0.0-1.0>
}}"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "code_impact":     {"affected_files": [], "description": "Chưa xác định"},
        "arch_impact":     {"components_affected": [], "description": "Chưa xác định"},
        "perf_impact":     {"risk_level": "medium", "description": "Cần đánh giá"},
        "security_impact": {"risk_level": "low", "description": "Cần kiểm tra"},
        "technical_debt":  "Chưa đánh giá",
        "testing_required": [],
        "confidence":      0.5,
    })

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Technical_Analyst] security={result.get('security_impact', {}).get('risk_level')} "
        f"perf={result.get('perf_impact', {}).get('risk_level')} ({elapsed:.2f}s)"
    )

    return {
        "technical_analyst_output": result,
        "investigation_logs":       logs,
        "execution_times":          _update_times(state, "Technical_Analyst", elapsed),
    }


# =============================================================================
# NODE 7 — EVIDENCE COLLECTOR
# =============================================================================

@traceable(name="Evidence_Collector", tags=["investigation", "evidence"])
def evidence_collector(state: InvestigationState) -> dict:
    """
    Tổng hợp bằng chứng từ toàn bộ 4 analysts.
    Mỗi evidence phải có: source, description, confidence, analyst.
    Output: evidence_list, evidence_count, evidence_confidence
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Evidence_Collector] Tổng hợp bằng chứng từ các analysts")

    biz_out  = state.get("business_analyst_output", {})
    feat_out = state.get("feature_analyst_output", {})
    sup_out  = state.get("support_analyst_output", {})
    tech_out = state.get("technical_analyst_output", {})

    analyst_data = "\n\n".join([
        _analyst_summary(biz_out,  "Business_Analyst"),
        _analyst_summary(feat_out, "Feature_Analyst"),
        _analyst_summary(sup_out,  "Support_Analyst"),
        _analyst_summary(tech_out, "Technical_Analyst"),
    ])

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Evidence Collector trong hệ thống điều tra AI. "
        "Tổng hợp và đánh giá chất lượng bằng chứng từ nhiều nguồn. "
        "Mỗi evidence phải có source, description, confidence. "
        "Loại bỏ bằng chứng trùng lặp hoặc mâu thuẫn. "
        "Chỉ trả về JSON hợp lệ."
    )
    user = f"""Tổng hợp bằng chứng từ các analysts:

{analyst_data[:3000]}

Trả về JSON:
{{
  "evidence_list": [
    {{
      "id": "ev1",
      "source": "<Business_Analyst|Feature_Analyst|Support_Analyst|Technical_Analyst>",
      "description": "<mô tả bằng chứng cụ thể>",
      "confidence": <0.0-1.0>,
      "type": "<finding|risk|observation|data_point>",
      "analyst": "<tên analyst>"
    }}
  ],
  "evidence_confidence": <weighted average 0.0-1.0>,
  "evidence_summary": "<tóm tắt toàn bộ bằng chứng>",
  "gaps": ["<khoảng trống thông tin 1>", "<khoảng trống 2>"]
}}

Yêu cầu: tối thiểu 5 evidence items từ ít nhất 2 nguồn khác nhau."""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "evidence_list":       [
            {"id": "ev1", "source": "fallback", "description": "Không parse được evidence", "confidence": 0.3, "type": "observation", "analyst": "unknown"}
        ],
        "evidence_confidence": 0.3,
        "evidence_summary":    "Tổng hợp thất bại",
        "gaps":                ["Cần điều tra thêm"],
    })

    ev_list  = result.get("evidence_list", [])
    ev_count = len(ev_list)
    ev_conf  = float(result.get("evidence_confidence", 0.5))

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Evidence_Collector] count={ev_count} confidence={ev_conf:.2f} ({elapsed:.2f}s)"
    )

    return {
        "evidence_list":       ev_list,
        "evidence_count":      ev_count,
        "evidence_confidence": ev_conf,
        "investigation_logs":  logs,
        "execution_times":     _update_times(state, "Evidence_Collector", elapsed),
        "metadata": {
            **(state.get("metadata") or {}),
            "evidence_gaps": result.get("gaps", []),
            "evidence_summary": result.get("evidence_summary", ""),
        },
    }


# =============================================================================
# NODE 8 — HYPOTHESIS GENERATOR
# =============================================================================

@traceable(name="Hypothesis_Generator", tags=["investigation", "hypothesis"])
def hypothesis_generator(state: InvestigationState) -> dict:
    """
    Sinh nhiều giả thuyết từ bằng chứng. Tối thiểu MIN_HYPOTHESES (3).
    Mỗi hypothesis: {hypothesis, probability, evidence: [str], risk_if_true}
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Hypothesis_Generator] Sinh giả thuyết từ bằng chứng")

    ev_list  = state.get("evidence_list", [])
    ev_conf  = state.get("evidence_confidence", 0.5)
    category = state.get("email_category", "")
    body     = state.get("email_body", "") or state.get("raw_email", "")

    ev_text = "\n".join(
        f"- [{e.get('id','?')}] [{e.get('source','?')}] {e.get('description','')} (conf={e.get('confidence',0):.1f})"
        for e in ev_list[:15]
    )

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Hypothesis Generator trong hệ thống điều tra AI. "
        "Nhiệm vụ: sinh NHIỀU giả thuyết khả thi từ bằng chứng — KHÔNG chỉ sinh 1 root cause. "
        "Mỗi giả thuyết phải khác biệt, có probability và evidence hỗ trợ. "
        "Chỉ trả về JSON hợp lệ."
    )
    user = f"""Sinh giả thuyết từ bằng chứng điều tra:

Category: {category}
Evidence confidence tổng thể: {ev_conf:.2f}

Bằng chứng thu thập được:
{ev_text}

Nội dung email gốc (tóm tắt):
{body[:800]}

Trả về JSON với array "hypotheses" chứa TỐI THIỂU {MIN_HYPOTHESES} giả thuyết:
{{
  "hypotheses": [
    {{
      "id": "h1",
      "hypothesis": "<phát biểu giả thuyết rõ ràng>",
      "probability": <0.0-1.0>,
      "evidence": ["<ev_id 1>", "<ev_id 2>"],
      "reasoning": "<lý do giả thuyết này hợp lý>",
      "risk_if_true": "<rủi ro nếu giả thuyết đúng>",
      "testable": true
    }}
  ]
}}

Lưu ý quan trọng:
- Tối thiểu {MIN_HYPOTHESES} giả thuyết — KHÔNG ít hơn
- Mỗi giả thuyết phải khác biệt về root cause
- Sắp xếp từ probability cao nhất đến thấp nhất"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {"hypotheses": []})
    hyps     = result.get("hypotheses", [])

    # Enforce minimum hypotheses
    if len(hyps) < MIN_HYPOTHESES:
        logger.warning(
            "Hypothesis_Generator: chỉ sinh %d hypotheses (min=%d) — thêm fallback",
            len(hyps), MIN_HYPOTHESES,
        )
        while len(hyps) < MIN_HYPOTHESES:
            idx = len(hyps) + 1
            hyps.append({
                "id": f"h{idx}",
                "hypothesis": f"Giả thuyết bổ sung {idx} — cần điều tra thêm",
                "probability": 0.2,
                "evidence":    [],
                "reasoning":   "Fallback hypothesis",
                "risk_if_true": "Chưa xác định",
                "testable":    False,
            })

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Hypothesis_Generator] count={len(hyps)} "
        f"top_prob={max((h.get('probability',0) for h in hyps), default=0):.2f} ({elapsed:.2f}s)"
    )

    return {
        "hypotheses":        hyps,
        "investigation_logs": logs,
        "execution_times":   _update_times(state, "Hypothesis_Generator", elapsed),
    }


# =============================================================================
# NODE 9 — SUSPICION EXPANDER
# =============================================================================

@traceable(name="Suspicion_Expander", tags=["investigation", "expansion"])
def suspicion_expander(state: InvestigationState) -> dict:
    """
    Mở rộng điều tra sang dependency, integration, downstream/upstream systems.
    Tìm điểm nghi ngờ, ảnh hưởng tiềm ẩn, lỗi dây chuyền.
    Output: suspicious_areas, risk_map, dependency_graph
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Suspicion_Expander] Mở rộng điều tra sang hệ thống liên quan")

    hyps     = state.get("hypotheses", [])
    feat_out = state.get("feature_analyst_output", {})
    tech_out = state.get("technical_analyst_output", {})
    ev_list  = state.get("evidence_list", [])

    modules  = feat_out.get("affected_modules", []) + tech_out.get("code_impact", {}).get("affected_files", [])
    hyp_text = "\n".join(
        f"- [{h.get('id','?')}] {h.get('hypothesis','')} (prob={h.get('probability',0):.2f})"
        for h in hyps[:5]
    )

    query    = f"dependency integration module system: {' '.join(modules[:5])}"
    code_ctx = _kb_search(query, "source_code_collection", n=4)
    biz_ctx  = _kb_search(f"process integration workflow: {' '.join(modules[:3])}", "business_collection", n=3)

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Suspicion Expander — chuyên tìm lỗi dây chuyền và ảnh hưởng tiềm ẩn. "
        "Nếu phát hiện vấn đề tại Module A → mở rộng sang dependencies, integrations, downstream, upstream. "
        "Xây dựng risk map và dependency graph. Chỉ trả về JSON hợp lệ."
    )
    user = f"""Mở rộng điều tra từ các modules và giả thuyết đã xác định:

Modules nghi ngờ: {', '.join(modules[:10]) or 'chưa xác định'}

Giả thuyết hiện tại:
{hyp_text}

Source Code Context:
{code_ctx[:800]}

Business Context:
{biz_ctx[:600]}

Trả về JSON:
{{
  "suspicious_areas": [
    {{
      "area": "<module/component/process>",
      "risk_level": "<low|medium|high|critical>",
      "description": "<tại sao nghi ngờ>",
      "dependencies": ["<module phụ thuộc vào>"],
      "downstream_impact": ["<hệ thống bị ảnh hưởng xuôi dòng>"],
      "upstream_cause": ["<nguồn gốc có thể từ đâu>"],
      "chain_failure_risk": "<mô tả rủi ro dây chuyền>"
    }}
  ],
  "risk_map": {{
    "<module>": {{
      "risk_score": <0-100>,
      "affected_by": ["<module>"],
      "affects": ["<module>"]
    }}
  }},
  "dependency_graph": {{
    "<module>": {{
      "depends_on": ["<module>"],
      "depended_by": ["<module>"]
    }}
  }},
  "cascade_scenarios": ["<kịch bản lỗi dây chuyền 1>", "<kịch bản 2>"]
}}"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "suspicious_areas":  [],
        "risk_map":          {},
        "dependency_graph":  {},
        "cascade_scenarios": [],
    })

    elapsed = time.perf_counter() - t0
    sus_count = len(result.get("suspicious_areas", []))
    logs.append(
        f"[Suspicion_Expander] suspicious_areas={sus_count} "
        f"cascade_scenarios={len(result.get('cascade_scenarios', []))} ({elapsed:.2f}s)"
    )

    return {
        "suspicious_areas":  result.get("suspicious_areas", []),
        "risk_map":          result.get("risk_map", {}),
        "dependency_graph":  result.get("dependency_graph", {}),
        "investigation_logs": logs,
        "execution_times":   _update_times(state, "Suspicion_Expander", elapsed),
        "metadata": {
            **(state.get("metadata") or {}),
            "cascade_scenarios": result.get("cascade_scenarios", []),
        },
    }


# =============================================================================
# NODE 10 — ROOT CAUSE ANALYZER
# =============================================================================

@traceable(name="Root_Cause_Analyzer", tags=["investigation", "root_cause"])
def root_cause_analyzer(state: InvestigationState) -> dict:
    """
    Tổng hợp toàn bộ phân tích để xác định root causes.
    Nhận biết revision context (retry_count > 0) và feedback.
    Output: root_causes, root_cause_confidence, affected_modules, impact_analysis
    """
    t0          = time.perf_counter()
    retry_count = state.get("retry_count", 0)
    mode        = "REVISION" if retry_count > 0 else "INITIAL"
    logs        = _append_log(state, f"[Root_Cause_Analyzer] Phân tích root cause (mode={mode}, retry={retry_count})")

    hyps      = state.get("hypotheses", [])
    sus_areas = state.get("suspicious_areas", [])
    ev_list   = state.get("evidence_list", [])
    feedback  = state.get("revision_feedback", "")
    biz_out   = state.get("business_analyst_output", {})
    tech_out  = state.get("technical_analyst_output", {})

    hyp_text = "\n".join(
        f"- [{h.get('id','?')}] {h.get('hypothesis','')} "
        f"(prob={h.get('probability',0):.2f}, risk={h.get('risk_if_true','')})"
        for h in hyps[:8]
    )
    sus_text = "\n".join(
        f"- [{s.get('area','?')}] risk={s.get('risk_level','')} — {s.get('description','')}"
        for s in sus_areas[:5]
    )
    ev_text = "\n".join(
        f"- [{e.get('id','?')}] {e.get('description','')} (conf={e.get('confidence',0):.1f})"
        for e in ev_list[:10]
    )

    revision_section = ""
    if retry_count > 0 and feedback:
        revision_section = f"""
FEEDBACK TỪ GLOBAL REVIEWER (lần retry {retry_count}):
{feedback}

Ưu tiên giải quyết các vấn đề được chỉ ra trong feedback trước."""

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Root Cause Analyzer chuyên nghiệp. "
        "Tổng hợp tất cả bằng chứng, giả thuyết, và suspicious areas để xác định root causes thực sự. "
        "Phân tích impact đầy đủ. Chỉ trả về JSON hợp lệ."
    )
    user = f"""Phân tích root cause từ toàn bộ dữ liệu điều tra:
{revision_section}

Giả thuyết (sắp xếp theo probability):
{hyp_text}

Suspicious Areas:
{sus_text}

Bằng chứng chính:
{ev_text}

Business Impact Summary: {biz_out.get('business_impact_summary', 'Chưa có')}
Security Risk: {tech_out.get('security_impact', {}).get('risk_level', 'Chưa xác định')}

Trả về JSON:
{{
  "root_causes": [
    {{
      "id": "rc1",
      "cause": "<mô tả root cause cụ thể>",
      "confidence": <0.0-1.0>,
      "supporting_evidence": ["<ev_id>", ...],
      "supporting_hypotheses": ["<h_id>", ...],
      "fix_suggestion": "<đề xuất sửa chữa cụ thể>",
      "priority": "<immediate|high|medium|low>",
      "category": "<code_bug|design_flaw|configuration|external|process>"
    }}
  ],
  "root_cause_confidence": <0.0-1.0>,
  "affected_modules": ["<module 1>", "<module 2>"],
  "impact_analysis": {{
    "user_impact":     "<mô tả tác động người dùng>",
    "business_impact": "<mô tả tác động business>",
    "technical_impact": "<mô tả tác động kỹ thuật>",
    "severity_overall": "<low|medium|high|critical>"
  }},
  "confidence_reasoning": "<giải thích mức confidence>"
}}"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "root_causes":           [{"id": "rc1", "cause": "Không xác định được", "confidence": 0.3, "fix_suggestion": "", "priority": "medium", "category": "unknown"}],
        "root_cause_confidence": 0.3,
        "affected_modules":      [],
        "impact_analysis":       {"user_impact": "Chưa xác định", "business_impact": "Chưa xác định", "technical_impact": "Chưa xác định", "severity_overall": "medium"},
        "confidence_reasoning":  "Parse thất bại",
    })

    rc_count = len(result.get("root_causes", []))
    rc_conf  = float(result.get("root_cause_confidence", 0.5))

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Root_Cause_Analyzer] root_causes={rc_count} confidence={rc_conf:.2f} ({elapsed:.2f}s)"
    )

    return {
        "root_causes":           result.get("root_causes", []),
        "root_cause_confidence": rc_conf,
        "affected_modules":      result.get("affected_modules", []),
        "impact_analysis":       result.get("impact_analysis", {}),
        "investigation_logs":    logs,
        "execution_times":       _update_times(state, "Root_Cause_Analyzer", elapsed),
    }


# =============================================================================
# NODE 11 — GLOBAL REVIEWER (GATEKEEPER)
# =============================================================================

@traceable(name="Global_Reviewer", tags=["investigation", "review"])
def global_reviewer(state: InvestigationState) -> dict:
    """
    Gatekeeper — không phải observer.
    Review completeness, consistency, hallucination, evidence quality, confidence.
    Output: review_score, review_approved, review_missing_sections, review_issues,
            review_hallucination_detected, review_confidence, revision_feedback
    """
    t0          = time.perf_counter()
    retry_count = state.get("retry_count", 0)
    logs        = _append_log(
        state,
        f"[Global_Reviewer] Review chất lượng (retry={retry_count}/{MAX_RETRIES})",
    )

    root_causes  = state.get("root_causes", [])
    hypotheses   = state.get("hypotheses", [])
    ev_list      = state.get("evidence_list", [])
    sus_areas    = state.get("suspicious_areas", [])
    impact       = state.get("impact_analysis", {})
    rc_conf      = state.get("root_cause_confidence", 0.0)
    ev_conf      = state.get("evidence_confidence", 0.0)
    affected     = state.get("affected_modules", [])
    biz_out      = state.get("business_analyst_output", {})
    sup_out      = state.get("support_analyst_output", {})
    inv_id       = state.get("investigation_id", "?")
    category     = state.get("email_category", "?")

    rc_text  = "\n".join(f"- [{r.get('id')}] {r.get('cause','')} (conf={r.get('confidence',0):.2f}, priority={r.get('priority','')})" for r in root_causes[:5])
    hyp_text = "\n".join(f"- [{h.get('id')}] {h.get('hypothesis','')} (prob={h.get('probability',0):.2f})" for h in hypotheses[:5])
    ev_text  = "\n".join(f"- [{e.get('id')}] {e.get('description','')} (conf={e.get('confidence',0):.2f})" for e in ev_list[:8])

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Global Reviewer — Gatekeeper chất lượng cao nhất trong hệ thống điều tra AI. "
        "Không approve nếu thiếu thông tin quan trọng, có hallucination, hoặc chất lượng thấp. "
        "Phải thật sự nghiêm khắc và chính xác. Chỉ trả về JSON hợp lệ."
    )
    user = f"""Review kết quả điều tra:

Investigation ID: {inv_id}
Category: {category}
Root Cause Confidence: {rc_conf:.2f}
Evidence Confidence: {ev_conf:.2f}
Hypotheses count: {len(hypotheses)} (tối thiểu {MIN_HYPOTHESES})
Evidence count: {len(ev_list)} (tối thiểu 5)
Affected modules: {', '.join(affected[:10]) or 'none'}

Root Causes:
{rc_text or '(trống)'}

Hypotheses:
{hyp_text or '(trống)'}

Evidence:
{ev_text or '(trống)'}

Business Impact: {biz_out.get('business_impact_summary', 'missing')}
User Impact: {sup_out.get('issue_description', 'missing')}
Impact Analysis: {_json.dumps(impact, ensure_ascii=False)[:500]}

Trả về JSON:
{{
  "score": <0-100>,
  "approved": <true|false>,
  "missing_sections": ["<section thiếu 1>", ...],
  "issues": ["<vấn đề cụ thể 1>", ...],
  "hallucination_detected": <true|false>,
  "hallucination_details": ["<entity nghi ngờ hallucination nếu có>"],
  "review_confidence": <0.0-1.0>,
  "revision_feedback": "<hướng dẫn cụ thể cho Revision_Analyst — nếu không approve>",
  "review_summary": "<nhận xét tổng thể>"
}}

Rules:
- score < 70 → approved = false
- missing_sections không rỗng → approved = false
- hallucination_detected = true → approved = false
- Nếu không approve → revision_feedback PHẢI chứa hướng dẫn cụ thể để sửa"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "score":                   0,
        "approved":                False,
        "missing_sections":        ["Parse reviewer output thất bại"],
        "issues":                  ["LLM không trả về JSON hợp lệ"],
        "hallucination_detected":  False,
        "hallucination_details":   [],
        "review_confidence":       0.0,
        "revision_feedback":       "Không parse được reviewer output — phải chạy lại toàn bộ phân tích.",
        "review_summary":          "Review thất bại",
    })

    score       = int(result.get("score", 0))
    approved    = bool(result.get("approved", False))
    missing     = list(result.get("missing_sections", []))
    issues      = list(result.get("issues", []))
    halluc      = bool(result.get("hallucination_detected", False))
    rev_conf    = float(result.get("review_confidence", 0.0))
    feedback    = str(result.get("revision_feedback", ""))

    # Enforce rules: override approved if criteria not met
    if score < PASS_SCORE or missing or halluc:
        approved = False

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Global_Reviewer] score={score} approved={approved} missing={len(missing)} "
        f"hallucination={halluc} confidence={rev_conf:.2f} ({elapsed:.2f}s)"
    )

    return {
        "review_score":                  score,
        "review_approved":               approved,
        "review_missing_sections":       missing,
        "review_issues":                 issues,
        "review_hallucination_detected": halluc,
        "review_confidence":             rev_conf,
        "revision_feedback":             feedback,
        "investigation_logs":            logs,
        "execution_times":               _update_times(state, "Global_Reviewer", elapsed),
        "metadata": {
            **(state.get("metadata") or {}),
            "last_review_score": score,
            "last_review_approved": approved,
            "review_summary": result.get("review_summary", ""),
        },
    }


# =============================================================================
# NODE 12 — REVISION ANALYST
# =============================================================================

@traceable(name="Revision_Analyst", tags=["investigation", "revision"])
def revision_analyst(state: InvestigationState) -> dict:
    """
    Nhận feedback từ Global_Reviewer và sửa kết quả phân tích.
    Cập nhật: hypotheses, suspicious_areas, evidence_list (bổ sung).
    Tăng retry_count. Sau đó route về Root_Cause_Analyzer.
    """
    retry_count = state.get("retry_count", 0) + 1
    t0          = time.perf_counter()
    logs        = _append_log(state, f"[Revision_Analyst] Sửa kết quả — retry #{retry_count}")

    feedback    = state.get("revision_feedback", "")
    missing     = state.get("review_missing_sections", [])
    issues      = state.get("review_issues", [])
    halluc_list = state.get("review_hallucination_detected", False)
    hyps        = list(state.get("hypotheses", []))
    sus_areas   = list(state.get("suspicious_areas", []))
    ev_list     = list(state.get("evidence_list", []))
    body        = state.get("email_body", "") or state.get("raw_email", "")

    hyp_text    = "\n".join(f"- [{h.get('id')}] {h.get('hypothesis','')} (prob={h.get('probability',0):.2f})" for h in hyps[:5])
    sus_text    = "\n".join(f"- {s.get('area','')} [risk={s.get('risk_level','')}]" for s in sus_areas[:5])

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Revision Analyst — chuyên sửa kết quả điều tra dựa trên feedback của reviewer. "
        "Phân tích feedback, xác định vấn đề cần sửa, cập nhật hypotheses và suspicious areas. "
        "Không bịa đặt thông tin không có bằng chứng. Chỉ trả về JSON hợp lệ."
    )
    user = f"""Sửa kết quả điều tra dựa trên feedback (lần sửa #{retry_count}):

FEEDBACK TỪ REVIEWER:
{feedback}

SECTIONS CÒN THIẾU: {', '.join(missing) or 'none'}
ISSUES: {chr(10).join(f'- {i}' for i in issues[:5])}

HYPOTHESES HIỆN TẠI:
{hyp_text}

SUSPICIOUS AREAS HIỆN TẠI:
{sus_text}

Email gốc (tham khảo):
{body[:1000]}

Trả về JSON:
{{
  "updated_hypotheses": [
    {{
      "id": "<id>",
      "hypothesis": "<hypothesis đã sửa hoặc mới>",
      "probability": <0.0-1.0>,
      "evidence": ["<ev_id>"],
      "reasoning": "<lý do>",
      "risk_if_true": "<rủi ro>",
      "testable": true,
      "revision_note": "<ghi chú về thay đổi>"
    }}
  ],
  "updated_suspicious_areas": [
    {{
      "area": "<area>",
      "risk_level": "<risk>",
      "description": "<mô tả đã bổ sung>",
      "dependencies": [],
      "downstream_impact": [],
      "upstream_cause": []
    }}
  ],
  "new_evidence": [
    {{
      "id": "<evN>",
      "source": "Revision_Analyst",
      "description": "<bằng chứng bổ sung từ re-analysis>",
      "confidence": <0.0-1.0>,
      "type": "observation",
      "analyst": "Revision_Analyst"
    }}
  ],
  "revision_summary": "<tóm tắt những gì đã sửa>"
}}

Lưu ý: updated_hypotheses phải chứa TỐI THIỂU {MIN_HYPOTHESES} items."""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {
        "updated_hypotheses":      hyps,
        "updated_suspicious_areas": sus_areas,
        "new_evidence":            [],
        "revision_summary":        "Parse thất bại — giữ nguyên",
    })

    new_hyps    = result.get("updated_hypotheses", hyps)
    new_sus     = result.get("updated_suspicious_areas", sus_areas)
    new_ev      = result.get("new_evidence", [])
    merged_ev   = ev_list + [e for e in new_ev if e.get("id") not in {x.get("id") for x in ev_list}]

    if len(new_hyps) < MIN_HYPOTHESES:
        new_hyps = hyps  # fallback to original if revision broke the count

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Revision_Analyst] retry={retry_count} hypotheses={len(new_hyps)} "
        f"new_evidence={len(new_ev)} ({elapsed:.2f}s)"
    )
    logs.append(f"[Revision_Analyst] Summary: {result.get('revision_summary', '')[:200]}")

    return {
        "hypotheses":        new_hyps,
        "suspicious_areas":  new_sus,
        "evidence_list":     merged_ev,
        "evidence_count":    len(merged_ev),
        "retry_count":       retry_count,
        "investigation_logs": logs,
        "execution_times":   _update_times(state, "Revision_Analyst", elapsed),
    }


# =============================================================================
# NODE 13 — HUMAN REVIEW
# =============================================================================

@traceable(name="Human_Review", tags=["investigation", "escalation"])
def human_review(state: InvestigationState) -> dict:
    """
    Escalation node. Tạo human review package khi:
    - review_confidence < ESCALATE_CONF (evidence quá yếu)
    - retry_count >= MAX_RETRIES (đã hết lần retry)
    Output: escalation_reason, human_review_package, final_report (interim)
    """
    t0          = time.perf_counter()
    retry_count = state.get("retry_count", 0)
    rev_conf    = state.get("review_confidence", 0.0)
    score       = state.get("review_score", 0)
    missing     = state.get("review_missing_sections", [])
    issues      = state.get("review_issues", [])
    logs        = _append_log(state, f"[Human_Review] Escalating — retry={retry_count} conf={rev_conf:.2f}")

    if rev_conf < ESCALATE_CONF:
        reason = f"Evidence confidence quá thấp ({rev_conf:.1%}) — yêu cầu xác minh thủ công"
    elif retry_count >= MAX_RETRIES:
        reason = f"Đã hết {MAX_RETRIES} lần retry (score={score}) — cần chuyên gia đánh giá"
    else:
        reason = "Escalation theo điều kiện hệ thống"

    root_causes  = state.get("root_causes", [])
    hypotheses   = state.get("hypotheses", [])
    ev_list      = state.get("evidence_list", [])
    impact       = state.get("impact_analysis", {})
    inv_id       = state.get("investigation_id", "?")
    category     = state.get("email_category", "?")
    objectives   = state.get("objectives", [])
    affected     = state.get("affected_modules", [])
    feedback     = state.get("revision_feedback", "")

    package = {
        "investigation_id":      inv_id,
        "category":              category,
        "escalation_reason":     reason,
        "retry_attempts":        retry_count,
        "last_review_score":     score,
        "review_confidence":     rev_conf,
        "missing_sections":      missing,
        "open_issues":           issues,
        "objectives":            objectives,
        "root_causes_attempted": root_causes,
        "hypotheses_count":      len(hypotheses),
        "evidence_count":        len(ev_list),
        "affected_modules":      affected,
        "impact_analysis":       impact,
        "last_reviewer_feedback": feedback,
        "requires_human_action": [
            "Xác minh root causes được AI đề xuất",
            "Bổ sung bằng chứng còn thiếu" if missing else None,
            "Kiểm tra hallucination entities" if state.get("review_hallucination_detected") else None,
            "Review các giả thuyết chưa được kiểm chứng",
        ],
    }
    package["requires_human_action"] = [a for a in package["requires_human_action"] if a]

    interim_report = f"""# [ESCALATED] Investigation Report — {inv_id}

## Trạng thái: CẦN XEM XÉT THỦ CÔNG

**Lý do escalate:** {reason}
**Score sau {retry_count} lần retry:** {score}/100
**Evidence confidence:** {rev_conf:.1%}

## Root Causes Được Đề Xuất (chưa được xác nhận)
""" + "\n".join(
        f"- **[{rc.get('id','?')}]** {rc.get('cause','')} "
        f"(confidence={rc.get('confidence',0):.0%}, priority={rc.get('priority','')})"
        for rc in root_causes
    ) + f"""

## Vấn Đề Chưa Giải Quyết
{chr(10).join(f'- {i}' for i in (missing + issues)[:10])}

## Yêu Cầu Từ Human Reviewer
{chr(10).join(f'- {a}' for a in package['requires_human_action'])}

*Tài liệu đầy đủ xem trong human_review_package.*
"""

    elapsed = time.perf_counter() - t0
    logs.append(f"[Human_Review] Package tạo thành công — {reason} ({elapsed:.2f}s)")

    return {
        "escalation_reason":    reason,
        "human_review_package": package,
        "final_report":         interim_report,
        "email_draft":          f"[CẦN XEM XÉT] Investigation {inv_id} đã được escalate: {reason}",
        "investigation_logs":   logs,
        "execution_times":      _update_times(state, "Human_Review", elapsed),
    }


# =============================================================================
# NODE 14 — REPORTER
# =============================================================================

@traceable(name="Reporter", tags=["investigation", "report"])
def reporter(state: InvestigationState) -> dict:
    """
    Chỉ chạy khi Global_Reviewer approved = True.
    Sinh final_report đầy đủ và email_draft.
    Sections: Executive Summary, Timeline, Hypotheses, Failure Chain,
              Root Cause, Suspicious Areas, Evidence, Impact Analysis, Recommendations
    """
    t0   = time.perf_counter()
    logs = _append_log(state, "[Reporter] Sinh báo cáo điều tra cuối cùng")

    inv_id      = state.get("investigation_id", "?")
    category    = state.get("email_category", "?")
    objectives  = state.get("objectives", [])
    root_causes = state.get("root_causes", [])
    hypotheses  = state.get("hypotheses", [])
    ev_list     = state.get("evidence_list", [])
    sus_areas   = state.get("suspicious_areas", [])
    impact      = state.get("impact_analysis", {})
    affected    = state.get("affected_modules", [])
    rc_conf     = state.get("root_cause_confidence", 0.0)
    biz_out     = state.get("business_analyst_output", {})
    feat_out    = state.get("feature_analyst_output", {})
    sup_out     = state.get("support_analyst_output", {})
    tech_out    = state.get("technical_analyst_output", {})
    score       = state.get("review_score", 0)
    retry_count = state.get("retry_count", 0)
    dep_graph   = state.get("dependency_graph", {})
    risk_map    = state.get("risk_map", {})

    llm = LLMRouter.get("expert")

    # Prepare structured data for prompt
    rc_text = "\n".join(
        f"**[{rc.get('id','?')}]** {rc.get('cause','')}\n"
        f"  - Confidence: {rc.get('confidence',0):.0%} | Priority: {rc.get('priority','')}\n"
        f"  - Gợi ý sửa: {rc.get('fix_suggestion','')}"
        for rc in root_causes
    )
    hyp_text = "\n".join(
        f"- [{h.get('id','?')}] {h.get('hypothesis','')} "
        f"(prob={h.get('probability',0):.0%})"
        for h in sorted(hypotheses, key=lambda x: x.get("probability", 0), reverse=True)
    )
    ev_text = "\n".join(
        f"- [{e.get('id','?')}] [{e.get('source','?')}] {e.get('description','')} "
        f"(conf={e.get('confidence',0):.0%})"
        for e in ev_list[:12]
    )
    sus_text = "\n".join(
        f"- [{s.get('area','?')}] risk={s.get('risk_level','')} — {s.get('description','')}"
        for s in sus_areas[:8]
    )
    biz_recs = biz_out.get("recommendations", [])
    feat_mods = feat_out.get("affected_modules", [])
    sec_risk = tech_out.get("security_impact", {}).get("risk_level", "N/A")
    perf_risk = tech_out.get("perf_impact", {}).get("risk_level", "N/A")
    user_issue = sup_out.get("issue_description", "N/A")
    severity = sup_out.get("severity", "medium")
    workaround = sup_out.get("workaround", None)

    system = (
        "Bạn là Technical Reporter chuyên nghiệp cho hệ thống Gift-Shop AI. "
        "Sinh báo cáo điều tra đầy đủ bằng tiếng Việt — chính xác, súc tích, không bịa đặt. "
        "Dựa chặt vào dữ liệu được cung cấp. Chỉ trả về JSON hợp lệ."
    )
    user = f"""Sinh báo cáo điều tra hoàn chỉnh:

THÔNG TIN ĐIỀU TRA:
- ID: {inv_id}
- Category: {category}
- Review Score: {score}/100
- Root Cause Confidence: {rc_conf:.0%}
- Retry attempts: {retry_count}
- Severity: {severity}
- Affected modules: {', '.join(affected[:10]) or 'N/A'}

ROOT CAUSES:
{rc_text}

HYPOTHESES:
{hyp_text}

EVIDENCE:
{ev_text}

SUSPICIOUS AREAS:
{sus_text}

USER ISSUE: {user_issue}
WORKAROUND: {workaround or 'Không có'}
SECURITY RISK: {sec_risk}
PERFORMANCE RISK: {perf_risk}
BUSINESS RECOMMENDATIONS: {'; '.join(biz_recs[:5])}

Trả về JSON:
{{
  "final_report": "<báo cáo markdown đầy đủ>",
  "email_draft": "<email draft tiếng Việt chuyên nghiệp>"
}}

Báo cáo PHẢI có đủ 9 sections:
1. Executive Summary
2. Timeline (dựa trên quá trình điều tra)
3. Hypotheses (tất cả, sắp xếp theo probability)
4. Failure Chain (chuỗi lỗi từ cause → effect)
5. Root Cause (chi tiết từng root cause)
6. Suspicious Areas (khu vực nghi ngờ + dependency)
7. Evidence (toàn bộ bằng chứng)
8. Impact Analysis (user + business + technical)
9. Recommendations (ưu tiên theo priority)"""

    raw_resp = _llm_invoke(llm, system, user)
    result   = _parse_json(raw_resp, {"final_report": "", "email_draft": ""})

    final_report = result.get("final_report", "")
    email_draft  = result.get("email_draft", "")

    # Fallback: build report directly if LLM didn't produce structured output
    if not final_report or len(final_report) < 200:
        final_report = _build_fallback_report(state, inv_id, rc_text, hyp_text, ev_text, sus_text, score)
    if not email_draft:
        email_draft = f"Kính gửi,\n\nĐiều tra {inv_id} đã hoàn tất (score={score}/100).\n\nVui lòng xem báo cáo đính kèm.\n\nTrân trọng,\nAI Investigation System"

    elapsed = time.perf_counter() - t0
    logs.append(f"[Reporter] Báo cáo sinh thành công — {len(final_report)} ký tự ({elapsed:.2f}s)")

    return {
        "final_report":       final_report,
        "email_draft":        email_draft,
        "investigation_logs": logs,
        "execution_times":    _update_times(state, "Reporter", elapsed),
    }


def _build_fallback_report(
    state: InvestigationState,
    inv_id: str,
    rc_text: str,
    hyp_text: str,
    ev_text: str,
    sus_text: str,
    score: int,
) -> str:
    """Xây dựng báo cáo trực tiếp từ state nếu LLM không sinh được."""
    impact  = state.get("impact_analysis", {})
    rc_conf = state.get("root_cause_confidence", 0.0)
    biz_out = state.get("business_analyst_output", {})
    biz_recs = biz_out.get("recommendations", [])
    return f"""# Investigation Report — {inv_id}

**Review Score:** {score}/100 | **Root Cause Confidence:** {rc_conf:.0%}

## 1. Executive Summary
{state.get('objectives', ['N/A'])[0]}

## 2. Timeline
- Phân loại email → Lập kế hoạch → Phân tích 4 analyst → Thu thập bằng chứng → Sinh giả thuyết → Mở rộng nghi ngờ → Xác định root cause → Review (score={score})

## 3. Hypotheses
{hyp_text or '(Không có)'}

## 4. Failure Chain
{chr(10).join(f"- {rc}" for rc in (state.get("root_causes") or [{'cause': 'N/A'}])[:3])}

## 5. Root Cause
{rc_text or '(Chưa xác định)'}

## 6. Suspicious Areas
{sus_text or '(Không có)'}

## 7. Evidence
{ev_text or '(Không có)'}

## 8. Impact Analysis
- **User Impact:** {impact.get('user_impact', 'N/A')}
- **Business Impact:** {impact.get('business_impact', 'N/A')}
- **Technical Impact:** {impact.get('technical_impact', 'N/A')}
- **Severity:** {impact.get('severity_overall', 'N/A')}

## 9. Recommendations
{chr(10).join(f'- {r}' for r in biz_recs[:5]) or '(Xem chi tiết trong business_analyst_output)'}
"""


# =============================================================================
# ROUTING FUNCTIONS
# =============================================================================

def _route_after_global_reviewer(state: InvestigationState) -> str:
    """
    PASS     → review_approved=True AND score>=70 AND no missing AND no hallucination → Reporter
    ESCALATE → review_confidence < 50.0 OR retry_count >= MAX_RETRIES              → Human_Review
    RETRY    → otherwise                                                              → Revision_Analyst
    """
    score       = state.get("review_score", 0)
    approved    = state.get("review_approved", False)
    missing     = state.get("review_missing_sections", [])
    halluc      = state.get("review_hallucination_detected", False)
    rev_conf    = state.get("review_confidence", 100.0)
    retry_count = state.get("retry_count", 0)

    # ESCALATE: evidence too weak
    if rev_conf < ESCALATE_CONF:
        logger.warning(
            "Global_Reviewer → ESCALATE (confidence=%.1f < %.1f) → Human_Review",
            rev_conf, ESCALATE_CONF,
        )
        return "Human_Review"

    # ESCALATE: max retries exhausted
    if retry_count >= MAX_RETRIES:
        logger.warning(
            "Global_Reviewer → ESCALATE (retry=%d >= MAX=%d) → Human_Review",
            retry_count, MAX_RETRIES,
        )
        return "Human_Review"

    # PASS: all quality criteria satisfied
    if approved and score >= PASS_SCORE and not missing and not halluc:
        logger.info("Global_Reviewer → PASS (score=%d) → Reporter", score)
        return "Reporter"

    # RETRY: fix and re-analyze
    logger.info(
        "Global_Reviewer → RETRY (score=%d, missing=%d, halluc=%s, retry=%d) → Revision_Analyst",
        score, len(missing), halluc, retry_count,
    )
    return "Revision_Analyst"


# =============================================================================
# GRAPH BUILDER
# =============================================================================

def build_investigation_graph() -> StateGraph:
    """
    Xây dựng Multi-Agent Investigation Graph (chưa compile).

    Nodes: 14
        Email_Classifier → Investigation_Orchestrator
        → Business_Analyst → Feature_Analyst → Support_Analyst → Technical_Analyst
        → Evidence_Collector → Hypothesis_Generator → Suspicion_Expander
        → Root_Cause_Analyzer → Global_Reviewer
            ├── PASS     → Reporter     → END
            ├── RETRY    → Revision_Analyst → Root_Cause_Analyzer (loop)
            └── ESCALATE → Human_Review → END
    """
    g = StateGraph(InvestigationState)

    # ── Register Nodes ────────────────────────────────────────────────────────
    g.add_node("Email_Classifier",          email_classifier)
    g.add_node("Investigation_Orchestrator", investigation_orchestrator)
    g.add_node("Business_Analyst",          business_analyst)
    g.add_node("Feature_Analyst",           feature_analyst)
    g.add_node("Support_Analyst",           support_analyst)
    g.add_node("Technical_Analyst",         technical_analyst)
    g.add_node("Evidence_Collector",        evidence_collector)
    g.add_node("Hypothesis_Generator",      hypothesis_generator)
    g.add_node("Suspicion_Expander",        suspicion_expander)
    g.add_node("Root_Cause_Analyzer",       root_cause_analyzer)
    g.add_node("Global_Reviewer",           global_reviewer)
    g.add_node("Revision_Analyst",          revision_analyst)
    g.add_node("Human_Review",              human_review)
    g.add_node("Reporter",                  reporter)

    # ── Linear Investigation Pipeline ─────────────────────────────────────────
    g.add_edge(START,                        "Email_Classifier")
    g.add_edge("Email_Classifier",           "Investigation_Orchestrator")
    g.add_edge("Investigation_Orchestrator", "Business_Analyst")
    g.add_edge("Business_Analyst",           "Feature_Analyst")
    g.add_edge("Feature_Analyst",            "Support_Analyst")
    g.add_edge("Support_Analyst",            "Technical_Analyst")
    g.add_edge("Technical_Analyst",          "Evidence_Collector")
    g.add_edge("Evidence_Collector",         "Hypothesis_Generator")
    g.add_edge("Hypothesis_Generator",       "Suspicion_Expander")
    g.add_edge("Suspicion_Expander",         "Root_Cause_Analyzer")
    g.add_edge("Root_Cause_Analyzer",        "Global_Reviewer")

    # ── Gatekeeper: PASS | RETRY | ESCALATE ───────────────────────────────────
    g.add_conditional_edges(
        "Global_Reviewer",
        _route_after_global_reviewer,
        {
            "Reporter":         "Reporter",
            "Revision_Analyst": "Revision_Analyst",
            "Human_Review":     "Human_Review",
        },
    )

    # ── Retry Loop: Revision → Root_Cause_Analyzer → Global_Reviewer ─────────
    g.add_edge("Revision_Analyst", "Root_Cause_Analyzer")

    # ── Terminal Nodes ─────────────────────────────────────────────────────────
    g.add_edge("Reporter",     END)
    g.add_edge("Human_Review", END)

    return g


# ── Module-level compiled singleton ───────────────────────────────────────────
investigation_graph = build_investigation_graph().compile()
logger.info("investigation_graph compiled — 14 nodes, retry_loop=3, escalation=Human_Review")
