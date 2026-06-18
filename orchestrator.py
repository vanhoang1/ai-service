"""
orchestrator.py — Central Orchestrator Router (Multi-Agent System Entry Point).

Full Topology:

    START
      │
      ▼
  Request_Classifier  ← heuristic logic; no LLM call (zero latency / zero cost)
      │
      │  _route_on_request_type(state["request_type"])
      │
      ├────── USER_CHAT ──────► user_subgraph (Business Agent)
      │                         │
      │              ┌──────────┤
      │              │  Request_Intake  (hermes3:8b — classify + keywords)
      │              │          │
      │              │   [route by category]
      │              │    ├── RAG_Error_Expert
      │              │    ├── RAG_Database_Expert
      │              │    ├── RAG_Feature_Expert
      │              │    └── RAG_General_Expert
      │              │          │
      │              │   Guardrails_Response  (scope check + anti-hallucination)
      │              └──────────┘
      │
      └────── ADMIN_EMAIL ────► admin_subgraph (Complex Multi-Agent)
                                │
                     ┌──────────┤
                     │  Agent_Investigator  (RAG tools + LLM root-cause analysis)
                     │          │
                     │  Agent_Reviewer      (independent QA → PASS or REVISION_NEEDED)
                     │          │
                     │    ┌─────┴──────┐
                     │    │            │
                     │  PASS     REVISION_NEEDED ──► Agent_Investigator (loop, max 2x)
                     │    │
                     │  Agent_Reporter   (technical report + email draft)
                     └──────────┘

Invoking the Orchestrator:

    User chat (from chat_server.py or direct test):
        state = {
            "request_type": "USER_CHAT",
            "raw_email":    "Làm thế nào để mở ca làm việc?",
        }
        result = orchestrator_graph.invoke(state)
        print(result["final_response"])

    Admin email (from email webhook or direct test):
        state = {
            "request_type": "ADMIN_EMAIL",
            "raw_email":    "Kính gửi đội kỹ thuật, hệ thống POS báo lỗi...",
            "payload": {"from": "admin@gift-shop.vn", "subject": "Lỗi POS"},
        }
        result = orchestrator_graph.invoke(state)
        print(result["final_report"])
        print(result["email_draft"])

LangGraph Studio:
    Run `langgraph dev` in the project root.
    Open https://smith.langchain.com/studio → select "orchestrator_graph".
    You will see:
      - Request_Classifier node
      - Two sub-graph blocks (user_subgraph, admin_subgraph)
      - Expand each block to inspect internal topology
      - Live run traces streamed to LangSmith
"""

import logging
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from langgraph.graph import END, START, StateGraph

from agents.state import SystemState
from agents.user_subgraph  import build_user_subgraph
from agents.admin_subgraph import build_admin_subgraph

logger = logging.getLogger("orchestrator")

# ── Compile sub-graphs once at module load ────────────────────────────────────
# Compiled sub-graphs are added as nodes: LangGraph Studio renders them as
# expandable blocks showing their internal topology.
_user_subgraph  = build_user_subgraph().compile()
_admin_subgraph = build_admin_subgraph().compile()


# =============================================================================
# REQUEST CLASSIFIER NODE
# =============================================================================

# Signals that indicate a formal admin/professional email rather than a user chat
_ADMIN_EMAIL_SIGNALS = frozenset([
    # Vietnamese formal email structure (high-precision signals only)
    # Đã loại "chào anh", "chào chị" — quá rộng, gây false-positive khi user chat thông thường
    # Đã loại "vui lòng hỗ trợ" — user chat cũng dùng cụm này
    "kính gửi", "chào team", "thân gửi", "kính chào",
    "trân trọng",           # closing formal email signature
    "đội kỹ thuật", "bộ phận kỹ thuật", "nhóm kỹ thuật",
    # English formal email patterns
    "dear ", "regards,", "sincerely,", "best regards",
    "from:", "\nto:", "subject:",
    # Structural / technical indicators — chỉ xuất hiện trong email báo cáo
    "bước tái hiện", "thông báo lỗi", "stack trace",
])


def request_classifier(state: SystemState) -> dict:
    """
    Phân loại request đến hệ thống thành USER_CHAT hoặc ADMIN_EMAIL.

    Priority:
      1. Nếu caller đã set request_type → giữ nguyên (zero-cost pass-through)
      2. Heuristic scan on raw_email content → ADMIN_EMAIL if email signals found
      3. Default → USER_CHAT

    Không gọi LLM: tiết kiệm chi phí + giảm latency cho mỗi request.
    """
    existing = state.get("request_type", "")
    if existing in ("USER_CHAT", "ADMIN_EMAIL"):
        logger.info("Request_Classifier: request_type=%r (set by caller — no change)", existing)
        return {}  # state unchanged

    raw_text   = (state.get("raw_email") or "").lower()
    found_sigs = [sig for sig in _ADMIN_EMAIL_SIGNALS if sig in raw_text]
    is_admin   = len(found_sigs) > 0

    request_type = "ADMIN_EMAIL" if is_admin else "USER_CHAT"
    logger.info(
        "Request_Classifier: heuristic → %s (signals found: %s)",
        request_type,
        found_sigs[:3],  # log first 3 matched signals
    )
    return {"request_type": request_type}


# =============================================================================
# ROUTING FUNCTION
# =============================================================================

def _route_on_request_type(state: SystemState) -> str:
    request_type = state.get("request_type", "USER_CHAT")
    if request_type == "ADMIN_EMAIL":
        logger.info("Orchestrator: routing → admin_subgraph")
        return "admin_subgraph"
    logger.info("Orchestrator: routing → user_subgraph")
    return "user_subgraph"


# =============================================================================
# BUILD ORCHESTRATOR
# =============================================================================

def build_orchestrator() -> StateGraph:
    """
    Xây dựng Central Orchestrator Graph (chưa compile).

    Sub-graphs được đăng ký dưới dạng compiled instances.
    LangGraph Studio sẽ render chúng như những khối riêng biệt
    có thể mở rộng để xem topology bên trong.
    """
    g = StateGraph(SystemState)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    g.add_node("Request_Classifier", request_classifier)
    g.add_node("user_subgraph",      _user_subgraph)    # compiled sub-graph as node
    g.add_node("admin_subgraph",     _admin_subgraph)   # compiled sub-graph as node

    # ── Edges ─────────────────────────────────────────────────────────────────
    g.add_edge(START, "Request_Classifier")

    g.add_conditional_edges(
        "Request_Classifier",
        _route_on_request_type,
        {
            "user_subgraph":  "user_subgraph",
            "admin_subgraph": "admin_subgraph",
        },
    )

    g.add_edge("user_subgraph",  END)
    g.add_edge("admin_subgraph", END)

    return g


# ── Module-level singleton (imported by graphs.py) ────────────────────────────
orchestrator_graph = build_orchestrator().compile()
logger.info("orchestrator_graph compiled — user_subgraph + admin_subgraph registered")


# =============================================================================
# CONVENIENCE WRAPPERS
# =============================================================================

def run_user_chat(question: str, **payload_kwargs) -> SystemState:
    """
    Shortcut: invoke orchestrator cho USER_CHAT.

    Args:
        question: câu hỏi của user nhân viên POS.
        **payload_kwargs: metadata tuỳ chọn (user_id, session_id, ...).
    """
    return orchestrator_graph.invoke({
        "request_type": "USER_CHAT",
        "raw_email":    question,
        "payload":      payload_kwargs or None,
    })


def run_admin_investigation(email_body: str, **payload_kwargs) -> SystemState:
    """
    Shortcut: invoke orchestrator cho ADMIN_EMAIL.

    Args:
        email_body: nội dung email / báo cáo của Admin.
        **payload_kwargs: metadata tuỳ chọn (sender, subject, timestamp, ...).
    """
    return orchestrator_graph.invoke({
        "request_type": "ADMIN_EMAIL",
        "raw_email":    email_body,
        "payload":      payload_kwargs or None,
    })

