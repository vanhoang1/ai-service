"""
agents/user_subgraph.py — Business Agent Sub-Graph (User Chat Route).

Topology:
                           START
                             │
                             ▼
                      Request_Intake           ← hermes3:8b — classify + extract keywords
                             │
                             │  _route_by_category(state["category"])
              ┌──────────────┼─────────────────┐
              ▼              ▼                  ▼              ▼
         RAG_Error     RAG_Database       RAG_Feature    RAG_General
      (source_code)    (business)      (both collections) (business)
                                                │
                        ────────────────────────┘ (all experts converge)
                             │
                             ▼
                    Guardrails_Response          ← scope check + anti-hallucination
                             │
                             ▼
                            END

Design Principles:
  - Cost-optimised: hermes3:8b intake + qwen2.5:7b RAG experts (configurable via LLMRouter)
  - Strict scope: only answers questions within Gift-Shop POS business domain
  - Anti-hallucination: if KB context is empty → polite refusal (no fabrication)
  - All existing intake_agent / expert agents reused unchanged (SystemState ⊇ AgentState)
"""

import logging

from langgraph.graph import END, START, StateGraph

from agents.state import SystemState
from agents.intake import intake_agent
from agents.experts import (
    db_expert_agent,
    error_expert_agent,
    feature_expert_agent,
    general_qa_agent,
)

logger = logging.getLogger("user_subgraph")

# ── Node name constants ───────────────────────────────────────────────────────
NODE_INTAKE    = "Request_Intake"
NODE_ERROR     = "RAG_Error_Expert"
NODE_DB        = "RAG_Database_Expert"
NODE_FEATURE   = "RAG_Feature_Expert"
NODE_GENERAL   = "RAG_General_Expert"
NODE_GUARDRAIL = "Guardrails_Response"

_REFUSAL_OUT_OF_SCOPE = (
    "Xin lỗi, câu hỏi này nằm ngoài phạm vi hỗ trợ của hệ thống Gift-Shop POS.\n\n"
    "Tôi chỉ có thể hỗ trợ các vấn đề liên quan đến:\n"
    "• Vận hành hệ thống POS (bán hàng, ca làm việc, quản lý nhân viên)\n"
    "• Lỗi kỹ thuật và debug hệ thống\n"
    "• Cơ sở dữ liệu và schema\n"
    "• Yêu cầu tính năng mới cho hệ thống\n\n"
    "Vui lòng liên hệ quản lý hoặc bộ phận kỹ thuật để được hỗ trợ thêm."
)

_REFUSAL_EMPTY_RESPONSE = (
    "Xin lỗi, hệ thống không thể tạo phản hồi cho yêu cầu này.\n"
    "Vui lòng thử lại hoặc liên hệ bộ phận kỹ thuật."
)


# =============================================================================
# GUARDRAILS NODE
# =============================================================================

def guardrails_response(state: SystemState) -> dict:
    """
    Kiểm tra phạm vi và chất lượng câu trả lời TRƯỚC khi gửi về user.

    Rule 1 — No KB context: nếu không tìm được ngữ cảnh trong Vector DB,
              rủi ro hallucination cao → từ chối lịch sự, KHÔNG tự bịa.
    Rule 2 — Empty response: expert trả về chuỗi rỗng → từ chối.
    Rule 3 — Pass: có ngữ cảnh và có response → đánh dấu guardrail_passed=True.
    """
    response = (state.get("final_response") or "").strip()
    context  = (state.get("context")  or "").strip()

    if not context or context == "(Không tìm thấy ngữ cảnh liên quan)":
        logger.info("Guardrails: KB context trống — áp dụng refusal (no_kb_context)")
        return {
            "final_response":  _REFUSAL_OUT_OF_SCOPE,
            "guardrail_passed": False,
            "guardrail_reason": "no_kb_context",
        }

    if not response:
        logger.info("Guardrails: final_response rỗng — áp dụng refusal (empty_response)")
        return {
            "final_response":  _REFUSAL_EMPTY_RESPONSE,
            "guardrail_passed": False,
            "guardrail_reason": "empty_response",
        }

    logger.info("Guardrails: PASS — response trong phạm vi nghiệp vụ")
    return {
        "guardrail_passed": True,
        "guardrail_reason": None,
    }


# =============================================================================
# ROUTING FUNCTION
# =============================================================================

def _route_by_category(state: SystemState) -> str:
    """Conditional edge: đọc category → chọn RAG expert node phù hợp."""
    mapping = {
        "error":       NODE_ERROR,
        "database":    NODE_DB,
        "new_feature": NODE_FEATURE,
        "general":     NODE_GENERAL,
    }
    category = str(state.get("category", ""))
    target = mapping.get(category, NODE_FEATURE)
    logger.info("UserSubgraph route: category=%r → %s", category, target)
    return target


# =============================================================================
# BUILD FUNCTION
# =============================================================================

def build_user_subgraph() -> StateGraph:
    """
    Xây dựng User Chat Sub-Graph (chưa compile).

    Dùng SystemState làm schema — tương thích hoàn toàn với AgentState
    vì SystemState là superset (các hàm agent chỉ dùng .get() trên dict).
    """
    g = StateGraph(SystemState)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    g.add_node(NODE_INTAKE,    intake_agent)
    g.add_node(NODE_ERROR,     error_expert_agent)
    g.add_node(NODE_DB,        db_expert_agent)
    g.add_node(NODE_FEATURE,   feature_expert_agent)
    g.add_node(NODE_GENERAL,   general_qa_agent)
    g.add_node(NODE_GUARDRAIL, guardrails_response)

    # ── Edges ─────────────────────────────────────────────────────────────────
    g.add_edge(START, NODE_INTAKE)

    # Conditional routing from intake to the appropriate RAG expert
    g.add_conditional_edges(
        NODE_INTAKE,
        _route_by_category,
        {
            NODE_ERROR:   NODE_ERROR,
            NODE_DB:      NODE_DB,
            NODE_FEATURE: NODE_FEATURE,
            NODE_GENERAL: NODE_GENERAL,
        },
    )

    # All RAG experts converge to guardrails before returning to orchestrator
    for expert_node in (NODE_ERROR, NODE_DB, NODE_FEATURE, NODE_GENERAL):
        g.add_edge(expert_node, NODE_GUARDRAIL)

    g.add_edge(NODE_GUARDRAIL, END)

    return g
