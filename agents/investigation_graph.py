"""
agents/investigation_graph.py — Hub-and-Spoke Coordinator-Centric Investigation Platform.

Topology:
    START → Investigation_Coordinator  (coordinator_phase="planning")
              ↓  next_action = first analyst | "Human_Review"
           [Business_Analyst | Support_Analyst | Technical_Analyst]
              ↓  back-edge → Coordinator  (coordinator_phase="dispatching")
           Investigation_Coordinator evaluates → dispatches next analyst or Evidence_Collector
              ↓  …
           Evidence_Collector → Coordinator → Root_Cause_Analyzer → Coordinator
              ↓  next_action = "Global_Reviewer" | "Technical_Analyst" (retry) | "Human_Review"
           Global_Reviewer → Coordinator → Reporter → END
           Human_Review → END

Design invariants:
    1. Single Investigation_Coordinator node — planning phase first call, dispatch phase thereafter
    2. All analysts + Evidence_Collector + Root_Cause_Analyzer + Global_Reviewer → Coordinator
    3. next_action (set only by coordinator) drives _route_from_coordinator
    4. investigation_plan.{pending,completed,retrying,stage} owns all scheduling decisions
    5. synthesis accumulates quality across agents
    6. human_questions generated ONLY inside _coordinator_dispatch
    7. Global_Reviewer scores only — never coordinates flow
    8. Human_Review packages coordinator content only — no LLM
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
from agents.agent_contracts import validate_agent_contract, strip_to_contract
from agents.knowledge_retrieval import (
    build_retrieval_plan,
    execute_retrieval_plan,
    kb_blocks_question,
)
from agents.evaluation_framework import evaluate_investigation
from llm_router import LLMRouter

logger = logging.getLogger("investigation_graph")

_ROOT = str(Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# =============================================================================
# CONSTANTS
# =============================================================================

MAX_COORDINATOR_ITERATIONS = 2   # retry cap for technical_analyst
PASS_SCORE                 = 70  # informational — global_reviewer score floor

_PLAN_KEY_TO_NODE: dict[str, str] = {
    "business_analyst":    "Business_Analyst",
    "support_analyst":     "Support_Analyst",
    "technical_analyst":   "Technical_Analyst",
    "evidence_collector":  "Evidence_Collector",
    "root_cause_analyzer": "Root_Cause_Analyzer",
    "global_reviewer":     "Global_Reviewer",
    "reporter":            "Reporter",
    "human_review":        "Human_Review",
}
_NODE_TO_PLAN_KEY = {v: k for k, v in _PLAN_KEY_TO_NODE.items()}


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
# ANTI-HALLUCINATION HELPERS
# =============================================================================

def _validate_no_category(output: dict[str, Any], email_category: str) -> list[str]:
    """
    Check that email_category does not appear as a feature/module/domain value
    in agent output.  Returns a list of violation descriptions (empty = clean).
    """
    cat = email_category.lower()
    violations: list[str] = []
    _CHECK_FIELDS = [
        "business_domain", "affected_feature",
        "known_modules", "candidate_modules", "unknown_modules",
    ]
    for field in _CHECK_FIELDS:
        val = output.get(field)
        if isinstance(val, str) and cat in val.lower():
            violations.append(f"{field}='{val}' contains email_category '{email_category}'")
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and cat in item.lower():
                    violations.append(f"{field} item '{item}' contains email_category")
    return violations


def _clean_category(value: Any, email_category: str) -> Any:
    """Return None if value is a string containing email_category; else return value unchanged."""
    if not value:
        return value
    cat = email_category.lower()
    if isinstance(value, str) and cat in value.lower():
        return None
    return value


def _merge_agent_output(
    plan_key:       str,
    state:          InvestigationState,
    email_category: str,
) -> dict[str, Any]:
    """
    Coordinator-only merge step.  Reads the agent's structured output from state
    and returns a dict of structured state field updates.

    This is the ONLY path by which agent outputs become part of InvestigationState.
    No agent is allowed to read another agent's output bag directly.
    """
    cat = email_category.lower()
    update: dict[str, Any] = {}

    def _strip_cat(lst: list) -> list[str]:
        return [m for m in (lst or []) if isinstance(m, str) and cat not in m.lower()]

    if plan_key == "business_analyst":
        out = state.get("business_analyst_output") or {}

        # Contamination check + fix
        issues = _validate_no_category(out, email_category)
        if issues:
            logger.warning("[Coordinator:Merge] business_analyst category contamination: %s", issues)

        update["business_domain"]     = _clean_category(out.get("business_domain", ""), email_category) or ""
        update["business_process"]    = out.get("business_process") or []
        update["affected_feature"]    = _clean_category(out.get("affected_feature"), email_category)
        update["business_findings"]   = out.get("business_findings") or []
        update["business_risks"]      = out.get("business_risks") or []
        update["business_confidence"] = float(out.get("business_confidence", 0.5))

        # Merge known_components (cleaned)
        new_known = _strip_cat(out.get("known_modules", []))
        update["known_components"] = list(dict.fromkeys(
            list(state.get("known_components") or []) + new_known
        ))
        update["unknown_components"] = list(dict.fromkeys(
            list(state.get("unknown_components") or []) + list(out.get("unknown_modules") or [])
        ))

        # Structured questions
        qs = [
            {"id": q.get("id", f"biz_q{i}"), "question": q.get("question", ""),
             "context": q.get("context", ""), "urgency": q.get("urgency", "medium")}
            for i, q in enumerate(out.get("questions") or [])
        ]
        if qs:
            update["questions_to_human"] = list(state.get("questions_to_human") or []) + qs

        # Confidence
        conf = dict(state.get("confidence") or {})
        conf["business"] = update["business_confidence"]
        update["confidence"] = conf

    elif plan_key == "support_analyst":
        out = state.get("support_analyst_output") or {}

        # Add issue description as a verified fact
        issue = out.get("issue_description", "")
        if issue:
            fact: dict = {"fact": issue, "source": "support_analyst", "confidence": float(out.get("confidence", 0.5))}
            update["verified_facts"] = list(state.get("verified_facts") or []) + [fact]

        # Severity → priority
        sev = out.get("severity", "medium")
        update["priority"] = sev if sev in ("critical", "high", "medium", "low") else "medium"

        # Structured questions from support analyst
        qs = [
            {"id": q.get("id", f"sup_q{i}"), "question": q.get("question", ""),
             "context": q.get("context", ""), "urgency": q.get("urgency", "medium")}
            for i, q in enumerate(out.get("questions") or [])
        ]
        if qs:
            update["questions_to_human"] = list(state.get("questions_to_human") or []) + qs

    elif plan_key == "technical_analyst":
        out = state.get("technical_analyst_output") or {}

        # Contamination check
        issues = _validate_no_category(out, email_category)
        if issues:
            logger.warning("[Coordinator:Merge] technical_analyst category contamination: %s", issues)

        cand_modules = _strip_cat(out.get("candidate_modules", []))
        cand_files   = list(out.get("candidate_files") or [])
        cand_funcs   = list(out.get("candidate_functions") or [])

        update["candidate_modules"]    = cand_modules
        update["candidate_files"]      = cand_files
        update["candidate_functions"]  = cand_funcs
        update["technical_risks"]      = out.get("technical_risks") or []
        update["technical_confidence"] = float(out.get("technical_confidence", 0.5))
        update["known_components"]     = list(dict.fromkeys(
            list(state.get("known_components") or []) + cand_modules
        ))

        # Technical findings → verified_facts
        facts = [
            {"fact": f.get("finding", ""), "source": "technical_analyst",
             "confidence": float(out.get("technical_confidence", 0.5)),
             "supporting_refs": [f.get("area", "")]}
            for f in (out.get("technical_findings") or []) if f.get("finding")
        ]
        update["verified_facts"] = list(state.get("verified_facts") or []) + facts

        conf = dict(state.get("confidence") or {})
        conf["technical"] = update["technical_confidence"]
        update["confidence"] = conf

    elif plan_key == "evidence_collector":
        out = state.get("evidence_collector_output") or {}

        # New contract field names: verified_facts, weak_evidence, evidence_score
        verified_facts_raw = out.get("verified_facts", [])
        weak_evidence_raw  = out.get("weak_evidence", [])
        missing            = out.get("missing_evidence", [])
        evidence_score     = float(out.get("evidence_score", 0.5))

        verified_ev: list[dict] = [
            {"id": e.get("id", f"ev{i}"), "description": e.get("description", ""),
             "source": e.get("source", "evidence_collector"),
             "confidence": float(e.get("confidence", 0.8)), "type": "verified"}
            for i, e in enumerate(verified_facts_raw)
        ]
        weak_ev: list[dict] = [
            {"id": e.get("id", f"ev_w{i}"), "description": e.get("description", ""),
             "source": e.get("source", "evidence_collector"),
             "confidence": float(e.get("confidence", 0.4)), "type": "weak"}
            for i, e in enumerate(weak_evidence_raw)
        ]
        all_evidence = verified_ev + weak_ev

        # Typed state fields
        update["verified_facts"]       = list(state.get("verified_facts") or []) + [
            {"fact": e["description"], "source": e["source"], "confidence": e["confidence"]}
            for e in verified_ev
        ]
        update["weak_evidence"]        = weak_ev
        update["evidence"]             = all_evidence
        update["evidence_score"]       = evidence_score
        update["missing_evidence"]     = [
            {"description": m.get("description", ""), "source": m.get("source", "")}
            for m in (missing or [])
        ]
        # Backward-compat
        update["evidence_list"]        = all_evidence
        update["evidence_count"]       = len(all_evidence)
        update["evidence_confidence"]  = evidence_score

        conf = dict(state.get("confidence") or {})
        conf["evidence"] = evidence_score
        update["confidence"] = conf

    elif plan_key == "root_cause_analyzer":
        out = state.get("root_cause_analyzer_output") or {}
        cands = out.get("candidate_root_causes", [])
        normalized = [
            {
                "id":                  rc.get("id", f"rc{i}"),
                "cause":               rc.get("cause", ""),
                "confidence":          float(rc.get("confidence", 0.5)),
                "supporting_evidence": rc.get("supporting_evidence", []),
                "fix_suggestion":      rc.get("fix_suggestion", ""),
                "priority":            rc.get("priority", "medium"),
                "category":            rc.get("category", "unknown"),
                "verified":            False,
            }
            for i, rc in enumerate(cands)
        ]
        update["candidate_root_causes"]   = normalized
        update["supported_evidence"]      = list(out.get("supported_evidence") or [])
        update["unsupported_hypothesis"]  = list(out.get("unsupported_hypothesis") or [])
        update["root_cause_confidence"]   = float(out.get("root_cause_confidence", 0.5))
        # backward compat
        update["impact_analysis"] = {}

    elif plan_key == "global_reviewer":
        out = state.get("global_reviewer_output") or {}
        score = max(0, min(100, int(out.get("score", 60))))
        update["review_score"]          = score
        update["review_hallucinations"] = list(out.get("hallucinations") or [])
        update["review_conflicts"]      = list(out.get("conflicts") or [])
        update["review_missing_info"]   = list(out.get("missing_information") or [])
        update["review_missing"]        = update["review_missing_info"]  # backward compat
        update["review_quality_issues"] = list(out.get("quality_issues") or [])
        retry = out.get("retry_target")
        update["review_retry_target"]   = retry if isinstance(retry, str) else ""
        # Derive review_notes from quality_issues + missing_information (1-liner)
        parts = list(out.get("quality_issues") or []) + list(out.get("missing_information") or [])
        update["review_notes"]          = "; ".join(parts[:3]) if parts else f"Score: {score}/100"

    return update


# =============================================================================
# HUB-AND-SPOKE COORDINATOR HELPERS
# =============================================================================

def _create_investigation_plan(category: str) -> dict:
    """Build the initial investigation plan based on email category."""
    _ANALYST_SCHEDULE: dict[str, list[str]] = {
        "feature_request":       ["business_analyst", "technical_analyst"],
        "bug_report":            ["business_analyst", "support_analyst", "technical_analyst"],
        "support_request":       ["business_analyst", "support_analyst"],
        "architecture_review":   ["business_analyst", "technical_analyst"],
        "investigation_request": ["business_analyst", "support_analyst", "technical_analyst"],
        "general_question":      ["business_analyst"],
    }
    analysts = list(_ANALYST_SCHEDULE.get(category, ["business_analyst", "technical_analyst"]))
    return {
        "pending":   analysts,   # queued agent keys
        "completed": [],         # finished agent keys
        "skipped":   [],
        "retrying":  {},         # {"technical_analyst": retry_count}
        "current":   None,       # who is dispatched / just returned
        "stage":     "analysts", # "analysts"|"evidence"|"root_cause"|"review"|"terminal"
    }


def _evaluate_agent_output(
    plan_key: str,
    state:    InvestigationState,
    ctx:      dict[str, Any],
) -> dict[str, Any]:
    """Evaluate quality of the most recently returned agent's output."""
    all_ctx = " ".join([
        ctx.get("business_context",    ""),
        ctx.get("technical_context",   ""),
        ctx.get("source_code_context", ""),
    ])
    quality: dict[str, Any] = {"confidence": 0.5, "unknown_claims": []}

    if plan_key == "business_analyst":
        out = state.get("business_analyst_output") or {}
        quality["confidence"] = float(out.get("business_confidence", 0.5))
        # Check business_findings[*].area for hallucinations
        areas = [str(f.get("area", "")) for f in (out.get("business_findings") or []) if f.get("area")]
        _, quality["unknown_claims"] = _verify_claims(areas, all_ctx)

    elif plan_key == "support_analyst":
        out = state.get("support_analyst_output") or {}
        quality["confidence"] = float(out.get("confidence", 0.5))

    elif plan_key == "technical_analyst":
        out = state.get("technical_analyst_output") or {}
        quality["confidence"] = float(out.get("technical_confidence", 0.5))
        # Check candidate_modules, candidate_files, and finding areas
        claims = (
            list(out.get("candidate_modules", [])) +
            list(out.get("candidate_files", [])) +
            [f.get("area", "") for f in (out.get("technical_findings") or []) if f.get("area")]
        )
        _, quality["unknown_claims"] = _verify_claims(claims, all_ctx)

    elif plan_key == "evidence_collector":
        quality["confidence"] = float(state.get("evidence_score", 0.5))

    elif plan_key == "root_cause_analyzer":
        quality["confidence"]  = float(state.get("root_cause_confidence", 0.5))
        candidates    = state.get("candidate_root_causes") or []
        known_objects = list(ctx.get("known_objects") or [])
        quality["verified_rcs"] = [
            rc for rc in candidates
            if _verify_root_cause(rc, all_ctx, known_objects)
        ]

    elif plan_key == "global_reviewer":
        quality["confidence"]    = float(state.get("review_score", 60)) / 100.0
        retry = state.get("review_retry_target", "")
        quality["retry_target"]  = retry
        quality["hallucinations"] = list(state.get("review_hallucinations") or [])

    return quality


def _decide_next_action(
    plan:      dict[str, Any],
    quality:   dict[str, Any],
    synthesis: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """
    Stage machine: decide next action and advance plan.
    Returns (next_action_str, updated_plan).
    """
    plan  = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v)
             for k, v in plan.items()}
    stage = plan.get("stage", "analysts")

    if stage == "analysts":
        pending = list(plan.get("pending", []))
        if pending:
            next_key        = pending[0]
            plan["pending"] = pending[1:]
            plan["current"] = next_key
            return _PLAN_KEY_TO_NODE[next_key], plan
        plan["stage"]   = "evidence"
        plan["current"] = "evidence_collector"
        return "Evidence_Collector", plan

    if stage == "evidence":
        plan["stage"]   = "root_cause"
        plan["current"] = "root_cause_analyzer"
        return "Root_Cause_Analyzer", plan

    if stage == "root_cause":
        verified_rcs = quality.get("verified_rcs", [])
        retrying     = dict(plan.get("retrying", {}))
        tech_quality = synthesis.get("quality_by_agent", {}).get("technical_analyst", {})
        tech_unknown = tech_quality.get("unknown_claims", [])

        if verified_rcs:
            plan["stage"]   = "review"
            plan["current"] = "global_reviewer"
            return "Global_Reviewer", plan

        retry_count = retrying.get("technical_analyst", 0)
        if len(tech_unknown) > 3 and retry_count < 1:
            retrying["technical_analyst"] = retry_count + 1
            plan["retrying"] = retrying
            plan["stage"]    = "analysts"
            plan["pending"]  = ["technical_analyst"]
            plan["current"]  = "technical_analyst"
            return "Technical_Analyst", plan

        plan["stage"]   = "terminal"
        plan["current"] = "human_review"
        return "Human_Review", plan

    if stage == "review":
        # If global_reviewer requested a retry on a specific agent, honour it
        retry_target = quality.get("retry_target", "")
        if retry_target and retry_target in _PLAN_KEY_TO_NODE:
            retrying = dict(plan.get("retrying", {}))
            retry_count = retrying.get(retry_target, 0)
            if retry_count < 1:
                retrying[retry_target] = retry_count + 1
                plan["retrying"] = retrying
                plan["stage"]    = "analysts"
                plan["pending"]  = [retry_target]
                plan["current"]  = retry_target
                return _PLAN_KEY_TO_NODE[retry_target], plan

        plan["stage"]   = "terminal"
        plan["current"] = "reporter"
        return "Reporter", plan

    return "Human_Review", plan


# =============================================================================
# COORDINATOR VALIDATE — PRIVATE HELPERS (cross-validation utilities)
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

    # Phase-4: suppress questions about things already documented in the KnowledgePackage
    result: list[str] = []
    for q in qs:
        q_str = str(q).strip()
        if not q_str:
            continue
        if kb_blocks_question(q_str, ctx):
            logger.info("[Coordinator:Questions] suppressed (KB-covered): %s", q_str[:80])
            continue
        result.append(q_str)
    return result[:5]


# =============================================================================
# NODE 1 — INVESTIGATION COORDINATOR (unified planning + dispatch)
# =============================================================================

def _coordinator_planning(state: InvestigationState) -> dict:
    """
    First coordinator call (coordinator_phase="planning"):
      1. Email classification (heuristic → LLM fallback)
      2. Entity extraction (LLM, intake model)
      3. KB retrieval from all 3 collections, multi-query, deduped
      4. Knowledge boundary: known_objects, unknown_objects, scope_status
      5. Create investigation_plan; set next_action to first agent
    Sets coordinator_context — unified read-only context for all downstream agents.
    """
    t0  = time.perf_counter()
    raw = (state.get("email_body") or state.get("raw_email") or "").strip()

    if not raw:
        reason = "Email đầu vào rỗng — không thể điều tra"
        empty_plan = {
            "pending": [], "completed": [], "skipped": [], "retrying": {},
            "current": None, "stage": "terminal",
        }
        return {
            "scope_status":    "OUT_OF_SCOPE",
            "boundary_reason": reason,
            "human_questions": ["Email đầu vào rỗng. Vui lòng cung cấp nội dung email cụ thể."],
            "agent_schedule":  {"business": False, "support": False, "technical": False},
            "coordinator_context": {
                "email": "", "category": "unknown",
                "business_context": "", "technical_context": "", "source_code_context": "",
                "known_objects": [], "unknown_objects": [], "scope_status": "OUT_OF_SCOPE",
            },
            "coordinator_phase":          "done",
            "investigation_plan":         empty_plan,
            "dispatch_history":           [],
            "next_action":                "Human_Review",
            "synthesis":                  {"quality_by_agent": {}, "unknown_claims": [], "overall_confidence": 0.0},
            "coordinator_iteration":      0,
            "candidate_root_causes":      [],
            "verified_root_causes":       [],
            "coordinator_validation_log": [],
            "coordinator_feedback":       "",
            "investigation_logs": [f"[Coordinator:Planning] {reason}"],
        }

    logs = _append_log(state, "[Coordinator:Planning] Bắt đầu khởi tạo điều tra")
    llm_intake = LLMRouter.get("intake")

    # 1. Classify
    category, confidence, reasoning = _classify_email(llm_intake, raw)
    logs.append(f"[Coordinator:Planning] category={category} confidence={confidence:.2f}")

    # 2. Extract entities
    entities = _extract_entities(llm_intake, raw, category)
    logs.append(f"[Coordinator:Planning] entities ({len(entities)}): {entities[:6]}")

    # 3. Build KB context — single RetrievalPlan, one structured pass, cached result
    inv_id_tmp = f"INV-{uuid.uuid4().hex[:8].upper()}"   # temporary; final id set below
    ret_plan = build_retrieval_plan(category, entities)
    ctx, ret_traces = execute_retrieval_plan(ret_plan, raw, entities, inv_id_tmp)

    # 4. Boundary check — coordinator owns entity matching; orchestrator owns KB access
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

    # 5. Create plan and first dispatch
    inv_id = inv_id_tmp   # reuse the id used to cache the KnowledgePackage
    schedule = _schedule_agents(category, scope)

    if scope == "OUT_OF_SCOPE":
        plan = {
            "pending": [], "completed": [], "skipped": [], "retrying": {},
            "current": None, "stage": "terminal",
        }
        next_action   = "Human_Review"
        next_phase    = "done"
        human_qs: list[str] = [
            f"Email có liên quan đến '{category}' nhưng không tìm thấy thực thể nào trong KB. "
            "Vui lòng xác nhận đây có thuộc phạm vi hệ thống Gift-Shop POS không?"
        ]
    else:
        plan  = _create_investigation_plan(category)
        # Pop first agent directly into dispatch
        first_key       = plan["pending"][0]
        plan["pending"] = plan["pending"][1:]
        plan["current"] = first_key
        next_action     = _PLAN_KEY_TO_NODE[first_key]
        next_phase      = "dispatching"
        human_qs        = []

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Coordinator:Planning] id={inv_id} scope={scope} first_action={next_action} ({elapsed:.2f}s)"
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
        # coordinator_context = full KnowledgePackage (superset of old format, backward compat)
        "coordinator_context":        ctx,
        "knowledge_package":          ctx,   # explicit Phase-4 field
        "retrieval_plan":             ret_plan,
        "retrieval_trace":            ret_traces,
        "coordinator_phase":          next_phase,
        "investigation_plan":         plan,
        "dispatch_history":           [{"phase": "planning", "category": category, "scope": scope, "first_action": next_action}],
        "next_action":                next_action,
        "synthesis":                  {"quality_by_agent": {}, "unknown_claims": [], "overall_confidence": 0.5},
        "coordinator_iteration":      0,
        "candidate_root_causes":      [],
        "verified_root_causes":       [],
        "human_questions":            human_qs,
        "coordinator_validation_log": [],
        "coordinator_feedback":       "",
        "investigation_logs":         logs,
        "execution_times":            _update_times(state, "Coordinator_Planning", elapsed),
        # Structured state fields — initialized empty, coordinator populates via _merge_agent_output
        "business_domain":        "",
        "business_process":       [],
        "affected_feature":       None,
        "business_findings":      [],
        "business_risks":         [],
        "business_confidence":    0.5,
        "known_components":       list(known),
        "unknown_components":     list(unknown),
        "candidate_modules":      [],
        "candidate_files":        [],
        "candidate_functions":    [],
        "technical_risks":        [],
        "technical_confidence":   0.5,
        "verified_facts":         [],
        "weak_evidence":          [],
        "evidence":               [],
        "evidence_score":         0.5,
        "missing_evidence":       [],
        "supported_evidence":     [],
        "unsupported_hypothesis": [],
        "questions_to_human":     [],
        "recommendations":        [],
        "confidence":             {"overall": 0.5, "business": 0.5, "technical": 0.5, "evidence": 0.5},
        "review_hallucinations":  [],
        "review_missing":         [],
        "review_missing_info":    [],
        "review_conflicts":       [],
        "review_quality_issues":  [],
        "review_retry_target":    "",
        "metadata": {
            **(state.get("metadata") or {}),
            "investigation_id": inv_id,
            "category":         category,
            "scope":            scope,
        },
    }


def _coordinator_dispatch(state: InvestigationState) -> dict:
    """
    Subsequent coordinator calls (coordinator_phase="dispatching"):
      1. Identify which agent just returned (plan["current"])
      2. Evaluate that agent's output quality
      3. Update synthesis
      4. Decide next action via stage machine (_decide_next_action)
      5. Set next_action, generate human_questions if routing to Human_Review
    """
    t0        = time.perf_counter()
    iteration = state.get("coordinator_iteration", 0)
    plan      = dict(state.get("investigation_plan") or {})
    ctx       = state.get("coordinator_context") or {}
    synthesis = dict(state.get("synthesis") or {
        "quality_by_agent": {}, "unknown_claims": [], "overall_confidence": 0.5,
    })
    dispatch_history = list(state.get("dispatch_history") or [])
    val_log          = list(state.get("coordinator_validation_log") or [])

    last_agent = plan.get("current")
    logs = _append_log(
        state,
        f"[Coordinator:Dispatch] agent={last_agent} stage={plan.get('stage')} iter={iteration}",
    )

    # Mark completed
    completed = list(plan.get("completed", []))
    if last_agent:
        completed.append(last_agent)
    plan["completed"] = completed

    email_category = state.get("email_category", "")

    # ── Step 0: Validate + sanitize agent output bag (contract enforcement) ──────
    # Agent output bags are keyed by e.g. "business_analyst_output".
    # validate_agent_contract operates on the raw bag, not the full state.
    _OUTPUT_BAG_KEY = {
        "business_analyst":    "business_analyst_output",
        "support_analyst":     "support_analyst_output",
        "technical_analyst":   "technical_analyst_output",
        "evidence_collector":  "evidence_collector_output",
        "root_cause_analyzer": "root_cause_analyzer_output",
        "global_reviewer":     "global_reviewer_output",
    }
    if last_agent and last_agent in _OUTPUT_BAG_KEY:
        bag_key = _OUTPUT_BAG_KEY[last_agent]
        raw_bag = state.get(bag_key) or {}
        is_valid, violations = validate_agent_contract(last_agent, raw_bag)
        if not is_valid:
            for v in violations:
                logger.warning("[Coordinator:Validate] contract violation — %s", v)
            # Strip out-of-contract fields before merging
            sanitized = strip_to_contract(last_agent, raw_bag)
            # Rebuild state with sanitized bag so _merge_agent_output reads clean data
            state = {**dict(state), bag_key: sanitized}  # type: ignore[assignment]
            logs.append(
                f"[Coordinator:Validate] {last_agent} output stripped "
                f"({len(raw_bag) - len(sanitized)} forbidden fields removed)"
            )
        else:
            logs.append(f"[Coordinator:Validate] {last_agent} output compliant ✓")

    # ── Step 1: Merge agent structured output into state fields ───────────────
    # This is the ONLY place where agent outputs become InvestigationState fields.
    merge_update: dict[str, Any] = {}
    if last_agent and last_agent in _PLAN_KEY_TO_NODE:
        merge_update = _merge_agent_output(last_agent, state, email_category)
        if merge_update:
            logs.append(
                f"[Coordinator:Dispatch] merged {last_agent} → "
                f"{list(merge_update.keys())}"
            )

    # Build a transient merged view for quality evaluation
    merged_state = {**dict(state), **merge_update}

    # ── Step 2: Evaluate output quality ──────────────────────────────────────
    quality: dict[str, Any] = {}
    if last_agent and (last_agent in _NODE_TO_PLAN_KEY or last_agent in _PLAN_KEY_TO_NODE):
        quality = _evaluate_agent_output(last_agent, merged_state, ctx)
        by_agent = dict(synthesis.get("quality_by_agent", {}))
        by_agent[last_agent] = quality
        synthesis["quality_by_agent"] = by_agent
        synthesis["unknown_claims"] = list(set(
            list(synthesis.get("unknown_claims", [])) +
            list(quality.get("unknown_claims", []))
        ))

    # ── Step 3: Coordinator feedback for retried agents ───────────────────────
    feedback = ""
    tech_unknown = quality.get("unknown_claims", [])
    if tech_unknown and last_agent == "technical_analyst":
        feedback = (
            f"Vòng trước bạn đề cập items không tồn tại trong KB: "
            f"{', '.join(tech_unknown[:5])}. "
            "Lần này chỉ sử dụng items có trong source_code_context và technical_context."
        )

    # ── Step 4: Promote verified root causes ──────────────────────────────────
    verified_rcs = list(state.get("verified_root_causes") or [])
    if last_agent == "root_cause_analyzer":
        verified_rcs = list(quality.get("verified_rcs", []))

    # ── Step 5: Stage machine → decide next action ────────────────────────────
    next_action, plan = _decide_next_action(plan, quality, synthesis)

    # ── Step 6: Generate human questions only when escalating ─────────────────
    human_qs = list(state.get("human_questions") or [])
    if next_action == "Human_Review" and not human_qs:
        all_unknown = list(set(
            list(merge_update.get("unknown_components", state.get("unknown_objects") or [])) +
            list(synthesis.get("unknown_claims", []))
        ))
        llm_intake = LLMRouter.get("intake")
        human_qs = _generate_human_questions(
            llm_intake,
            unknown_objects=all_unknown,
            unknown_claims=list(synthesis.get("unknown_claims", [])),
            candidates=state.get("candidate_root_causes") or [],
            ctx=ctx,
        )

    # Also flatten questions_to_human → human_questions (flat list, for Human_Review node)
    if not human_qs:
        sq = list(merge_update.get("questions_to_human", state.get("questions_to_human") or []))
        if sq:
            human_qs = [q.get("question", "") for q in sq if q.get("question")]

    # ── Backward-compat decision label ────────────────────────────────────────
    if next_action == "Human_Review":
        decision = "NEEDS_HUMAN"
    elif next_action in ("Technical_Analyst", "Support_Analyst", "Business_Analyst"):
        decision = "RERUN_AGENT"
    else:
        decision = "APPROVED"

    dispatch_entry: dict[str, Any] = {
        "iteration":             iteration,
        "last_agent":            last_agent,
        "quality_confidence":    quality.get("confidence", 0.5),
        "unknown_claims_count":  len(quality.get("unknown_claims", [])),
        "next_action":           next_action,
        "stage":                 plan.get("stage"),
        "verified_rcs":          len(verified_rcs),
    }
    dispatch_history.append(dispatch_entry)
    val_log.append(dispatch_entry)

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Coordinator:Dispatch] → {next_action} (iter={iteration}, decision={decision}) ({elapsed:.2f}s)"
    )

    return {
        **merge_update,  # structured state field updates come first
        "coordinator_phase":          "done" if next_action in ("Reporter", "Human_Review") else "dispatching",
        "investigation_plan":         plan,
        "next_action":                next_action,
        "synthesis":                  synthesis,
        "dispatch_history":           dispatch_history,
        "coordinator_iteration":      iteration + 1,
        "coordinator_feedback":       feedback,
        "verified_root_causes":       verified_rcs,
        "validation_decision":        decision,
        "rerun_target":               _NODE_TO_PLAN_KEY.get(next_action, "") if decision == "RERUN_AGENT" else "",
        "human_questions":            human_qs,
        "coordinator_validation_log": val_log,
        "investigation_logs":         logs,
        "execution_times":            _update_times(state, "Coordinator_Dispatch", elapsed),
    }


@traceable(name="Investigation_Coordinator", tags=["coordinator"])
def investigation_coordinator(state: InvestigationState) -> dict:
    """Hub-and-spoke coordinator. Routes by coordinator_phase: planning → dispatch."""
    phase = state.get("coordinator_phase", "planning")
    if phase == "planning":
        return _coordinator_planning(state)
    return _coordinator_dispatch(state)


# =============================================================================
# NODE 2 — BUSINESS ANALYST
# =============================================================================

@traceable(name="Business_Analyst", tags=["coordinator", "analyst"])
def business_analyst(state: InvestigationState) -> dict:
    """
    Phân tích business impact — reads coordinator_context only, no self-retrieval.
    Returns structured JSON: business_domain, affected_feature, known_modules, etc.
    email_category is NEVER used as a feature/module/domain name.
    """
    if not (state.get("agent_schedule") or {}).get("business", True):
        return {}

    t0       = time.perf_counter()
    logs     = _append_log(state, "[Business_Analyst] Phân tích business impact")
    ctx      = state.get("coordinator_context") or {}
    body     = ctx.get("email", state.get("raw_email", ""))
    subject  = state.get("email_subject", "")
    category = state.get("email_category", "")
    feedback = state.get("coordinator_feedback", "")
    biz_ctx  = ctx.get("business_context", "(không có ngữ cảnh)")
    known_str = ", ".join(list(ctx.get("known_objects") or [])[:15]) or "chưa xác định"

    fb_block = f"\nCoordinator feedback (áp dụng lần này):\n{feedback}\n" if feedback else ""

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Business Analyst cho hệ thống Gift-Shop POS. "
        "Trách nhiệm DUY NHẤT: phân tích nghiệp vụ — domain, process, findings, risks.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. workflow_category là NHÃN ĐỊNH TUYẾN — KHÔNG phải tên tính năng hay module. "
        "KHÔNG đặt giá trị của workflow_category vào bất kỳ field nào.\n"
        "2. affected_feature = tên tính năng THỰC TẾ từ email body (hoặc null nếu không rõ).\n"
        "3. Chỉ liệt kê module CÓ TRONG Knowledge Base.\n"
        "4. KHÔNG sinh: candidate_modules, technical_findings, file_path, function_name, "
        "architecture, root_cause, fix_suggestion. JSON only."
    )
    user = f"""Phân tích Business Impact:

=== Email ===
workflow_category: {category}  ← NHÃN ĐỊNH TUYẾN, không phải tên tính năng
Subject: {subject}
Body:
{body[:2000]}
{fb_block}
=== Knowledge Base (business domain) ===
{biz_ctx[:2000]}

Components đã xác nhận trong KB: {known_str}

Trả về JSON (KHÔNG dùng '{category}' trong bất kỳ field nào):
{{
  "business_domain":    "<domain từ KB — ví dụ: Order Management, Inventory, Payment>",
  "business_process":   ["<quy trình nghiệp vụ bị ảnh hưởng>"],
  "affected_feature":   "<tên tính năng THỰC TẾ từ email body, hoặc null>",
  "business_findings":  [
    {{"area": "<tên nghiệp vụ từ KB>", "finding": "<phát hiện>", "severity": "<low|medium|high>", "impact": "<mô tả tác động>"}}
  ],
  "business_risks":     [{{"risk": "<rủi ro nghiệp vụ>", "impact": "<low|medium|high>", "probability": "<low|medium|high>"}}],
  "known_modules":      ["<module CÓ trong KB>"],
  "unknown_modules":    ["<đề cập trong email nhưng không có trong KB>"],
  "questions":          [{{"id": "biz_q1", "question": "<câu hỏi>", "context": "<ngữ cảnh>", "urgency": "<high|medium|low>"}}],
  "business_confidence": <0.0-1.0>
}}"""

    raw = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "business_domain":     "",
        "business_process":    [],
        "affected_feature":    None,
        "business_findings":   [],
        "business_risks":      [],
        "known_modules":       [],
        "unknown_modules":     [],
        "questions":           [],
        "business_confidence": 0.5,
    })

    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Business_Analyst] domain={result.get('business_domain')} "
        f"feature={result.get('affected_feature')} "
        f"findings={len(result.get('business_findings', []))} ({elapsed:.2f}s)"
    )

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

    t0       = time.perf_counter()
    logs     = _append_log(state, "[Support_Analyst] Phân tích user issue")
    ctx      = state.get("coordinator_context") or {}
    body     = ctx.get("email", state.get("raw_email", ""))
    category = state.get("email_category", "")
    biz_ctx  = ctx.get("business_context", "(không có)")
    feedback = state.get("coordinator_feedback", "")
    fb_block = f"\nCoordinator feedback:\n{feedback}\n" if feedback else ""

    # Read structured state fields set by coordinator after business analyst
    business_domain  = state.get("business_domain", "")
    affected_feature = state.get("affected_feature")

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Support Analyst cho hệ thống Gift-Shop POS. "
        "Phân tích vấn đề kỹ thuật từ email và thông tin đã được xác nhận (structured state). "
        "\nQUY TẮC: workflow_category (bug_report, ...) là NHÃN ĐỊNH TUYẾN, không phải tên tính năng. "
        "KHÔNG bịa thêm thông tin không có trong email hoặc ngữ cảnh. JSON only."
    )
    user = f"""Phân tích User Issue:

=== State (từ InvestigationState) ===
business_domain:  {business_domain or 'chưa xác định'}
affected_feature: {affected_feature or 'chưa xác định — KHÔNG suy diễn từ workflow_category'}
workflow_category: {category}  ← chỉ để định tuyến

=== Email Body ===
{body[:2000]}
{fb_block}
=== Knowledge Base (business context) ===
{biz_ctx[:1200]}

Trả về JSON:
{{
  "issue_description":  "<mô tả vấn đề rõ ràng từ email>",
  "reproduction_steps": ["<bước 1>", "<bước 2>"],
  "severity":           "<low|medium|high|critical>",
  "affected_users":     "<ước lượng hoặc 'Không xác định được'>",
  "workaround":         "<giải pháp tạm thời từ KB, hoặc null>",
  "error_messages":     ["<thông báo lỗi từ email nếu có>"],
  "questions":          [{{"id": "sup_q1", "question": "<câu hỏi>", "context": "<ngữ cảnh>", "urgency": "<high|medium|low>"}}],
  "confidence": <0.0-1.0>
}}"""

    raw = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "issue_description":  "Không parse được mô tả",
        "reproduction_steps": [],
        "severity":           "medium",
        "affected_users":     "Không xác định được",
        "workaround":         None,
        "error_messages":     [],
        "questions":          [],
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
    logs = _append_log(state, "[Technical_Analyst] Bắt đầu phân tích technical impact")

    ctx      = state.get("coordinator_context") or {}
    body     = ctx.get("email", state.get("raw_email", ""))
    code_ctx = ctx.get("source_code_context", "(không có)")
    tech_ctx = ctx.get("technical_context", "(không có)")
    category = state.get("email_category", "")
    feedback = state.get("coordinator_feedback", "")
    fb_block = (
        f"\nCoordinator feedback:\n{feedback}\n"
        if feedback else ""
    )

    # Read structured state fields set by coordinator (from business_analyst merge)
    business_domain  = state.get("business_domain", "")
    affected_feature = state.get("affected_feature")
    known_components = state.get("known_components") or ctx.get("known_objects", [])

    # Phase-4: use Module Resolver output from KnowledgePackage (more reliable than regex on known_components)
    kb_known_modules = ctx.get("known_modules", [])   # from Module Resolver
    kb_known_apis    = ctx.get("known_apis", [])       # from API path extractor
    known_files = [o for o in known_components if any(ext in o for ext in [".py", ".ts", ".js", ".go", ".java", ".sql"])]
    known_apis  = kb_known_apis or [o for o in known_components if re.match(r"(?:GET|POST|PUT|DELETE|PATCH)\s+/", o)]

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Technical Analyst cho hệ thống Gift-Shop POS. "
        "Trách nhiệm DUY NHẤT: phân tích technical impact — modules, files, functions, findings, risks.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. workflow_category là NHÃN ĐỊNH TUYẾN — KHÔNG phải tên module, component, hay tính năng.\n"
        "2. candidate_modules chỉ liệt kê modules CÓ TRONG source_code_context hoặc technical_context.\n"
        "3. candidate_files chỉ liệt kê files CÓ TRONG source_code_context.\n"
        "4. technical_findings chỉ mô tả items CÓ TRONG context được cung cấp.\n"
        "5. KHÔNG sinh: business_domain, recommendations, human_questions, root_cause, fix_suggestion. "
        "JSON only."
    )
    user = f"""Phân tích Technical Impact:

=== Structured State (read-only inputs) ===
business_domain:  {business_domain or 'chưa xác định'}
affected_feature: {affected_feature or 'chưa xác định — KHÔNG suy diễn từ workflow_category'}
workflow_category: {category}  ← NHÃN ĐỊNH TUYẾN, không dùng làm tên module/tính năng
known_components: {', '.join(known_components[:10]) or 'chưa xác định'}

=== KB Module Resolver (Phase-4 — chỉ dùng các tên này) ===
known_modules: {', '.join(kb_known_modules[:20]) or 'chưa xác định'}
known_apis:    {', '.join(known_apis[:10]) or 'chưa xác định'}

=== Email ===
{body[:1200]}
{fb_block}
=== Source Code Context (từ KB) ===
{code_ctx[:2000]}

=== Technical Context (từ KB) ===
{tech_ctx[:800]}

Files đã xác nhận trong KB: {', '.join(known_files[:8]) or 'chưa xác định'}

Trả về JSON (CHỈ các field được liệt kê):
{{
  "candidate_modules":   ["<chỉ modules CÓ TRONG technical_context hoặc source_code_context>"],
  "candidate_files":     ["<chỉ files CÓ TRONG source_code_context>"],
  "candidate_functions": ["<chỉ functions/methods CÓ TRONG source_code_context>"],
  "technical_findings": [
    {{
      "area":     "<tên file/function/module từ context — không tự đặt>",
      "finding":  "<mô tả phát hiện kỹ thuật>",
      "severity": "<low|medium|high|critical>",
      "evidence": "<trích dẫn từ context>"
    }}
  ],
  "technical_risks": [
    {{"risk": "<rủi ro kỹ thuật>", "severity": "<low|medium|high|critical>", "description": "<mô tả>"}}
  ],
  "technical_confidence": <0.0-1.0>
}}"""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "candidate_modules":    [],
        "candidate_files":      [],
        "candidate_functions":  [],
        "technical_findings":   [],
        "technical_risks":      [],
        "technical_confidence": 0.5,
    })

    elapsed   = time.perf_counter() - t0
    n_modules = len(result.get("candidate_modules") or [])
    n_files   = len(result.get("candidate_files") or [])
    logs.append(f"[Technical_Analyst] modules={n_modules} files={n_files} ({elapsed:.2f}s)")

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
    logs = _append_log(state, "[Evidence_Collector] Tổng hợp bằng chứng từ structured state")

    ctx      = state.get("coordinator_context") or {}
    category = state.get("email_category", "")

    # Read ONLY structured state fields set by coordinator (no analyst text blobs)
    business_domain   = state.get("business_domain", "")
    affected_feature  = state.get("affected_feature")
    known_components  = state.get("known_components") or ctx.get("known_objects", [])
    candidate_modules = state.get("candidate_modules") or []
    candidate_files   = state.get("candidate_files") or []
    verified_facts_in = state.get("verified_facts") or []

    # Read typed structured analyst outputs (coordinator already merged these into state)
    business_findings = state.get("business_findings") or []
    business_risks    = state.get("business_risks") or []
    tech_findings     = state.get("technical_analyst_output", {}).get("technical_findings", [])
    tech_risks        = state.get("technical_risks") or []
    sup_out           = state.get("support_analyst_output") or {}

    structured_context = _json.dumps({
        "business_domain":    business_domain,
        "affected_feature":   affected_feature,
        "known_components":   known_components[:10],
        "candidate_modules":  candidate_modules[:8],
        "candidate_files":    candidate_files[:8],
        "business_findings":  business_findings[:5],
        "business_risks":     business_risks[:4],
        "technical_findings": tech_findings[:6],
        "technical_risks":    tech_risks[:4],
        "support_issue":      sup_out.get("issue_description", ""),
        "workaround":         sup_out.get("workaround", ""),
        "existing_facts":     verified_facts_in[:4],
    }, ensure_ascii=False, indent=2)

    known_str = ", ".join(known_components[:15]) or "chưa xác định"

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Evidence Collector cho hệ thống Gift-Shop POS. "
        "Trách nhiệm DUY NHẤT: tổng hợp verified_facts, weak_evidence, missing_evidence từ structured state.\n"
        "QUY TẮC:\n"
        "1. workflow_category là NHÃN ĐỊNH TUYẾN — KHÔNG dùng làm tên module hay nguồn bằng chứng.\n"
        "2. Chỉ dùng components/modules CÓ TRONG known_components hoặc candidate_modules.\n"
        "3. KHÔNG sinh: candidate_root_causes, fix_suggestion, business_domain, candidate_modules.\n"
        "4. missing_evidence mô tả CỤ THỂ thông tin còn thiếu. JSON only."
    )
    user = f"""Tổng hợp bằng chứng từ Structured State:

workflow_category: {category}  ← NHÃN ĐỊNH TUYẾN, không dùng làm nguồn evidence

=== Structured State ===
{structured_context[:3500]}

=== Known Components trong KB: {known_str} ===

Trả về JSON (CHỈ các field được liệt kê):
{{
  "verified_facts": [
    {{
      "id":          "ev1",
      "description": "<fact được xác nhận từ business_findings hoặc technical_findings>",
      "source":      "<business_analyst|support_analyst|technical_analyst>",
      "confidence":  <0.7-1.0>
    }}
  ],
  "weak_evidence": [
    {{
      "id":          "wev1",
      "description": "<bằng chứng yếu hoặc chưa xác nhận>",
      "source":      "<analyst>",
      "confidence":  <0.0-0.6>
    }}
  ],
  "missing_evidence": [
    {{"description": "<thông tin cụ thể còn thiếu — không phải tên category>", "source": "<module/area>"}}
  ],
  "evidence_score": <0.0-1.0>
}}"""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "verified_facts":  [],
        "weak_evidence":   [],
        "missing_evidence": [{"description": "Cần điều tra thêm", "source": "unknown"}],
        "evidence_score":   0.3,
    })

    n_verified = len(result.get("verified_facts") or [])
    n_weak     = len(result.get("weak_evidence") or [])
    elapsed    = time.perf_counter() - t0
    logs.append(f"[Evidence_Collector] verified_facts={n_verified} weak={n_weak} ({elapsed:.2f}s)")

    # Agents return ONLY their output bag — coordinator handles all state merging
    return {
        "evidence_collector_output": result,
        "investigation_logs":        logs,
        "execution_times":           _update_times(state, "Evidence_Collector", elapsed),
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
    logs = _append_log(state, "[Root_Cause_Analyzer] Sinh candidate root causes từ structured evidence")

    ctx      = state.get("coordinator_context") or {}
    category = state.get("email_category", "")
    feedback = state.get("coordinator_feedback", "")
    fb_block = f"\nCoordinator feedback:\n{feedback}\n" if feedback else ""

    # Read ONLY structured state fields (coordinator-merged) — no text blob access
    business_domain   = state.get("business_domain", "")
    affected_feature  = state.get("affected_feature")
    known_components  = state.get("known_components") or ctx.get("known_objects", [])
    candidate_modules = state.get("candidate_modules") or []
    candidate_files   = state.get("candidate_files") or []

    # Read typed evidence from state (set by coordinator after merging EC output)
    verified_facts = state.get("verified_facts") or []
    weak_evidence  = state.get("weak_evidence") or []
    evidence       = state.get("evidence") or []
    # Fallback: if coordinator hasn't merged EC output yet, read raw evidence_collector_output
    if not evidence and not verified_facts:
        ec_out = state.get("evidence_collector_output") or {}
        verified_facts = ec_out.get("verified_facts", [])
        weak_evidence  = ec_out.get("weak_evidence", [])

    tech_risks = state.get("technical_risks") or []

    def _ev_line(e: dict) -> str:
        return (
            f"- [{e.get('id','?')}] {e.get('description','')} "
            f"[src={e.get('source','')} conf={float(e.get('confidence', 0)):.1f}]"
        )

    ev_text = "\n".join(_ev_line(e) for e in (verified_facts + weak_evidence)[:10])
    known_str    = ", ".join(known_components[:20]) or "chưa xác định"
    modules_str  = ", ".join(candidate_modules[:10]) or "chưa xác định"
    files_str    = ", ".join(candidate_files[:8]) or "chưa xác định"

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Root Cause Analyzer cho hệ thống Gift-Shop POS. "
        "Trách nhiệm DUY NHẤT: sinh CANDIDATE root causes từ structured evidence.\n"
        "QUY TẮC:\n"
        "1. workflow_category là NHÃN ĐỊNH TUYẾN — KHÔNG dùng làm tên nguyên nhân hay module.\n"
        "2. Chỉ dùng modules/files CÓ TRONG known_components, candidate_modules, candidate_files.\n"
        "3. Kết quả là CANDIDATES chưa được xác minh — Coordinator sẽ verify.\n"
        "4. KHÔNG sinh: questions, recommendations, email_draft, business_domain. JSON only."
    )
    user = f"""Sinh candidate root causes từ Structured Evidence:
{fb_block}
=== workflow_category: {category} ← NHÃN ĐỊNH TUYẾN ===
business_domain:   {business_domain or 'chưa xác định'}
affected_feature:  {affected_feature or 'chưa xác định'}
known_components:  {known_str}
candidate_modules: {modules_str}
candidate_files:   {files_str}

=== Structured Evidence (từ Evidence Collector) ===
{ev_text or 'Chưa có bằng chứng'}

=== Technical Risks ===
{_json.dumps(tech_risks[:4], ensure_ascii=False)}

Trả về JSON (CHỈ các field được liệt kê):
{{
  "candidate_root_causes": [
    {{
      "id":                  "rc1",
      "cause":               "<nguyên nhân — chỉ dùng component/module/file đã xác nhận>",
      "confidence":          <0.0-1.0>,
      "supporting_evidence": ["<evidence id từ verified_facts hoặc weak_evidence>"],
      "fix_suggestion":      "<đề xuất — chỉ dùng module/file đã xác nhận hoặc 'Chưa xác định'>",
      "priority":            "<immediate|high|medium|low>",
      "category":            "<code_bug|design_flaw|configuration|external|process>"
    }}
  ],
  "supported_evidence":      ["<evidence id được sử dụng để support ít nhất một root cause>"],
  "unsupported_hypothesis":  ["<nguyên nhân không thể substantiate từ evidence hiện tại>"],
  "root_cause_confidence":   <0.0-1.0>
}}"""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "candidate_root_causes": [{
            "id": "rc1", "cause": "Chưa xác định được",
            "confidence": 0.3, "fix_suggestion": "Cần điều tra thêm",
            "priority": "medium", "category": "unknown",
            "supporting_evidence": [],
        }],
        "supported_evidence":     [],
        "unsupported_hypothesis": [],
        "root_cause_confidence":  0.3,
    })

    candidates = result.get("candidate_root_causes", [])
    elapsed    = time.perf_counter() - t0
    logs.append(
        f"[Root_Cause_Analyzer] candidates={len(candidates)} "
        f"supported_ev={len(result.get('supported_evidence',[]))} ({elapsed:.2f}s)"
    )

    # Agent returns ONLY its output bag — coordinator handles all state merging
    return {
        "root_cause_analyzer_output": result,
        "investigation_logs":         logs,
        "execution_times":            _update_times(state, "Root_Cause_Analyzer", elapsed),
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

    # Read ONLY structured state fields — no analyst output bags
    inv_id       = state.get("investigation_id", "?")
    verified_rcs = state.get("verified_root_causes") or []
    candidates   = state.get("candidate_root_causes") or []
    verified_facts = state.get("verified_facts") or []
    weak_evidence  = state.get("weak_evidence") or []
    evidence       = state.get("evidence") or []
    missing_evidence = state.get("missing_evidence") or []
    business_domain   = state.get("business_domain", "")
    affected_feature  = state.get("affected_feature")
    candidate_modules = state.get("candidate_modules") or []
    sup_out      = state.get("support_analyst_output") or {}

    rc_text = "\n".join(
        f"- [{r.get('id','?')}] {r.get('cause','')} (conf={r.get('confidence',0):.2f}, priority={r.get('priority','')})"
        for r in (verified_rcs or candidates)[:5]
    )
    ev_text = "\n".join(
        f"- [{e.get('id','?')}] {e.get('description','')} (conf={e.get('confidence',0):.2f})"
        for e in (verified_facts + weak_evidence or evidence)[:8]
    )

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Global Reviewer — đánh giá CHẤT LƯỢNG điều tra. "
        "Trách nhiệm DUY NHẤT: chấm điểm và phát hiện vấn đề chất lượng.\n"
        "QUY TẮC:\n"
        "1. KHÔNG sinh: root_cause, candidate_modules, business_domain, evidence, recommendations.\n"
        "2. KHÔNG tạo: câu hỏi, email_draft, fix_suggestion.\n"
        "3. hallucinations = claims không có bằng chứng hỗ trợ.\n"
        "4. retry_target = agent nên chạy lại nếu có vấn đề nghiêm trọng (hoặc null). JSON only."
    )
    user = f"""Đánh giá chất lượng điều tra:

Investigation ID: {inv_id}
business_domain:  {business_domain or 'chưa xác định'}
affected_feature: {affected_feature or 'chưa xác định'}
candidate_modules: {', '.join(candidate_modules[:8]) or 'N/A'}
User Issue: {sup_out.get('issue_description', 'N/A')}

Root Causes ({len(verified_rcs)} verified / {len(candidates)} candidates):
{rc_text or '(trống)'}

Evidence ({len(verified_facts)} verified / {len(weak_evidence)} weak):
{ev_text or '(trống)'}

Missing Evidence: {len(missing_evidence)} items

Trả về JSON (CHỈ các field được liệt kê):
{{
  "score":               <0-100>,
  "hallucinations":      ["<claim cụ thể không có bằng chứng>"],
  "conflicts":           ["<mâu thuẫn cụ thể trong điều tra>"],
  "missing_information": ["<section hoặc thông tin bắt buộc còn thiếu>"],
  "quality_issues":      ["<vấn đề về chất lượng văn phong hoặc cấu trúc>"],
  "retry_target":        "<agent_key hoặc null — ví dụ: 'technical_analyst'>"
}}

Giảm điểm khi: thiếu section | mâu thuẫn nội tại | hallucination rõ ràng.
retry_target chỉ đặt khi có vấn đề nghiêm trọng cần sửa."""

    raw    = _llm_invoke(llm, system, user)
    result = _parse_json(raw, {
        "score":               60,
        "hallucinations":      [],
        "conflicts":           [],
        "missing_information": [],
        "quality_issues":      [],
        "retry_target":        None,
    })

    score   = max(0, min(100, int(result.get("score", 60))))
    elapsed = time.perf_counter() - t0
    logs.append(
        f"[Global_Reviewer] score={score} hallucinations={len(result.get('hallucinations',[]))} "
        f"retry_target={result.get('retry_target')} ({elapsed:.2f}s)"
    )

    # Agent returns ONLY its output bag — coordinator handles all state merging
    return {
        "global_reviewer_output": result,
        "investigation_logs":     logs,
        "execution_times":        _update_times(state, "Global_Reviewer", elapsed),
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
    # Structured state fields (Single Source of Truth)
    business_domain   = state.get("business_domain", "")
    affected_feature  = state.get("affected_feature")
    verified_rcs      = state.get("verified_root_causes") or []
    candidates        = state.get("candidate_root_causes") or []
    evidence          = state.get("evidence") or []
    missing_evidence  = state.get("missing_evidence") or []
    questions_to_human = state.get("questions_to_human") or []
    recommendations   = state.get("recommendations") or []
    confidence        = state.get("confidence") or {}
    unknown_components = state.get("unknown_components") or state.get("unknown_objects") or []
    affected          = state.get("affected_modules") or []

    # Backward-compat fallback for evidence
    ev_list = evidence if evidence else (state.get("evidence_list") or [])
    impact  = state.get("impact_analysis") or {}
    rc_conf = state.get("root_cause_confidence", confidence.get("overall", 0.0))
    score   = state.get("review_score", 0)
    val_log = state.get("coordinator_validation_log") or []

    # Support data from structured state where possible
    sup_out    = state.get("support_analyst_output") or {}
    tech_out   = state.get("technical_analyst_output") or {}
    user_issue = sup_out.get("issue_description", "N/A")
    severity   = sup_out.get("severity", "medium")
    workaround = sup_out.get("workaround")
    sec_risk   = (tech_out.get("security_impact") or {}).get("risk_level", "N/A")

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

    recs_text = "\n".join(
        f"- [{r.get('priority','?')}] {r.get('action','')} — {r.get('rationale','')}"
        for r in recommendations[:8]
    )

    questions_text = "\n".join(
        f"- [{q.get('urgency','?')}] {q.get('question','')}"
        for q in questions_to_human[:5]
    )

    unknown_note = ""
    if unknown_components:
        unknown_note = (
            f"\n\n**⚠ Thực thể chưa xác minh được từ KB:** "
            f"{', '.join(unknown_components[:8])}"
        )

    llm = LLMRouter.get("expert")

    system = (
        "Bạn là Technical Reporter cho hệ thống Gift-Shop AI. "
        "Sinh báo cáo điều tra chính xác, súc tích, không bịa đặt. "
        "Dựa chặt vào dữ liệu structured state được cung cấp. JSON only."
    )
    user = f"""Sinh báo cáo điều tra hoàn chỉnh:

THÔNG TIN ĐIỀU TRA:
- ID: {inv_id}
- business_domain: {business_domain or 'chưa xác định'}
- affected_feature: {affected_feature or 'chưa xác định'}
- Review Score: {score}/100 | RC Confidence: {rc_conf:.0%}
- Severity: {severity} | Affected modules: {', '.join(affected[:10]) or 'N/A'}
- Validation iterations: {len(val_log)}

VERIFIED ROOT CAUSES:
{rc_text}

EVIDENCE ({len(ev_list)} items):
{ev_text}

CANDIDATE ROOT CAUSES (chưa xác minh): {len(candidates)} items
MISSING EVIDENCE: {'; '.join(e.get('description','') for e in missing_evidence[:3])}
USER ISSUE: {user_issue}
WORKAROUND: {workaround or 'Không có'}
SECURITY RISK: {sec_risk}
RECOMMENDATIONS:
{recs_text or 'Xem section 6'}
QUESTIONS TO HUMAN:
{questions_text or 'Không có'}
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
# NODE 11 — EVALUATOR  (post-investigation, read-only)
# =============================================================================

@traceable(name="Evaluator", tags=["evaluation"])
def evaluator(state: InvestigationState) -> dict:
    """
    Post-investigation evaluation node.

    ARCHITECTURE CONTRACT:
      - Reads InvestigationState. Never modifies investigation fields.
      - Persists EvaluationReport to evaluation_store.
      - Returns ONLY evaluation_* fields (separate namespace).
      - Runs after Reporter or Human_Review — always the final node.
      - Non-blocking: exceptions are caught and logged; investigation is unaffected.
    """
    logs = _append_log(state, "[Evaluator] Computing investigation quality score")
    try:
        report = evaluate_investigation(dict(state))

        # Persist to evaluation store (non-blocking — exception caught below)
        try:
            from evaluation_store import save_evaluation
            save_evaluation(report)
            logs.append(
                f"[Evaluator] Saved evaluation {report['evaluation_id']} "
                f"score={report['overall_score']:.3f} grade={report['quality_grade']}"
            )
        except Exception as store_exc:
            logger.warning("[Evaluator] Could not save to evaluation_store: %s", store_exc)

        alert_strs = [a.get("message", "") for a in report.get("alerts", [])]
        if alert_strs:
            for msg in alert_strs:
                logs.append(f"[Evaluator:Alert] {msg}")

        return {
            "evaluation_id":     report["evaluation_id"],
            "evaluation_score":  report["overall_score"],
            "evaluation_grade":  report["quality_grade"],
            "evaluation_alerts": report.get("alerts", []),
            "investigation_logs": logs,
        }
    except Exception as exc:
        logger.exception("[Evaluator] Evaluation failed (non-critical): %s", exc)
        logs.append(f"[Evaluator] ERROR: {exc}")
        return {
            "evaluation_id":     "",
            "evaluation_score":  0.0,
            "evaluation_grade":  "F",
            "evaluation_alerts": [],
            "investigation_logs": logs,
        }


# =============================================================================
# ROUTING
# =============================================================================

def _route_from_coordinator(state: InvestigationState) -> str:
    """Single routing function — reads next_action set exclusively by coordinator."""
    action = state.get("next_action", "Human_Review")
    logger.info("Coordinator → %s", action)
    return action


# =============================================================================
# GRAPH BUILDER
# =============================================================================

def build_investigation_graph() -> StateGraph:
    """
    Build the Hub-and-Spoke Investigation Graph (uncompiled).

    Nodes: 10
        Investigation_Coordinator (unified planning + dispatch)
        Business_Analyst | Support_Analyst | Technical_Analyst
        Evidence_Collector | Root_Cause_Analyzer
        Global_Reviewer
        Reporter → Evaluator (read-only, post-investigation) → END
        Human_Review → Evaluator → END

    All non-terminal agents return to Investigation_Coordinator via back-edge.
    Evaluator is the sole terminal node — always runs, never modifies investigation state.
    """
    g = StateGraph(InvestigationState)

    # ── Register nodes ────────────────────────────────────────────────────────
    g.add_node("Investigation_Coordinator", investigation_coordinator)
    g.add_node("Business_Analyst",          business_analyst)
    g.add_node("Support_Analyst",           support_analyst)
    g.add_node("Technical_Analyst",         technical_analyst)
    g.add_node("Evidence_Collector",        evidence_collector)
    g.add_node("Root_Cause_Analyzer",       root_cause_analyzer)
    g.add_node("Global_Reviewer",           global_reviewer)
    g.add_node("Reporter",                  reporter)
    g.add_node("Human_Review",              human_review)
    g.add_node("Evaluator",                 evaluator)   # post-investigation, read-only

    # ── Entry ─────────────────────────────────────────────────────────────────
    g.add_edge(START, "Investigation_Coordinator")

    # ── Coordinator → any node via next_action ─────────────────────────────────
    g.add_conditional_edges(
        "Investigation_Coordinator",
        _route_from_coordinator,
        {
            "Business_Analyst":    "Business_Analyst",
            "Support_Analyst":     "Support_Analyst",
            "Technical_Analyst":   "Technical_Analyst",
            "Evidence_Collector":  "Evidence_Collector",
            "Root_Cause_Analyzer": "Root_Cause_Analyzer",
            "Global_Reviewer":     "Global_Reviewer",
            "Reporter":            "Reporter",
            "Human_Review":        "Human_Review",
        },
    )

    # ── Hub-and-spoke back-edges: all non-terminal agents → Coordinator ────────
    for _agent_node in [
        "Business_Analyst", "Support_Analyst", "Technical_Analyst",
        "Evidence_Collector", "Root_Cause_Analyzer", "Global_Reviewer",
    ]:
        g.add_edge(_agent_node, "Investigation_Coordinator")

    # ── Terminal flow: Reporter / Human_Review → Evaluator → END ──────────────
    # Evaluator is read-only: returns only evaluation_* fields (never modifies
    # investigation fields).  Both paths converge here so every investigation
    # gets an evaluation regardless of outcome.
    g.add_edge("Reporter",     "Evaluator")
    g.add_edge("Human_Review", "Evaluator")
    g.add_edge("Evaluator",    END)

    return g


# ── Module-level compiled singleton ──────────────────────────────────────────
try:
    investigation_graph = build_investigation_graph().compile()
    logger.info(
        "investigation_graph compiled — 10 nodes (+ Evaluator), hub-and-spoke, "
        "max_iterations=%d", MAX_COORDINATOR_ITERATIONS
    )
except Exception as _exc:
    logger.error("investigation_graph compile failed: %s", _exc)
    raise
