"""
workflow.py — LangGraph StateGraph: điều phối toàn bộ luồng xử lý email.

Topology của đồ thị:

                    ┌─────────────────┐
  START ──────────► │   IntakeNode    │  (hermes3:8b — phân loại & trích từ khóa)
                    └────────┬────────┘
                             │  router_logic(state["category"])
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
    ErrorExpertNode   DBExpertNode   FeatureExpertNode
    (source_code)     (business)     (cả hai collections)
              │              │              │
              └──────────────┼──────────────┘
                             ▼
                            END

Router đọc state["category"] và điều hướng về đúng Expert Node.
Mọi node đều trả về dict partial — LangGraph tự merge vào state tập trung.
"""

import logging
import sys
import textwrap
from pathlib import Path

# Load .env TRƯỚC khi import LangChain để env vars được áp dụng sớm nhất
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from langgraph.graph import END, START, StateGraph

from agents.experts import db_expert_agent, error_expert_agent, feature_expert_agent, general_qa_agent
from agents.intake import intake_agent
from agents.state import AgentState, Category

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("workflow")

# ── Tên các node (hằng số tránh magic string) ────────────────────────────────
NODE_INTAKE  = "IntakeNode"
NODE_ERROR   = "ErrorExpertNode"
NODE_DB      = "DBExpertNode"
NODE_FEATURE = "FeatureExpertNode"
NODE_GENERAL = "GeneralQANode"

# ── Bảng ánh xạ category → node ──────────────────────────────────────────────
_CATEGORY_TO_NODE: dict[str, str] = {
    "error":       NODE_ERROR,
    "database":    NODE_DB,
    "new_feature": NODE_FEATURE,
    "general":     NODE_GENERAL,
}


# ── Hàm router ───────────────────────────────────────────────────────────────

def router_logic(state: AgentState) -> str:
    """
    Conditional edge function: đọc category từ state, trả về tên node tiếp theo.

    Nếu category không hợp lệ hoặc None → fallback về FeatureExpertNode
    để đồ thị không bao giờ bị dead-end.
    """
    category: Category | None = state.get("category")
    target = _CATEGORY_TO_NODE.get(str(category), NODE_FEATURE)
    logger.info("Router: category='%s' → '%s'", category, target)
    return target


# ── Xây dựng đồ thị ──────────────────────────────────────────────────────────

def build_graph():
    """
    Khởi tạo, đăng ký nodes, thêm edges và compile StateGraph.

    Returns:
        CompiledGraph — gọi .invoke(initial_state) để chạy pipeline.
    """
    graph = StateGraph(AgentState)

    # Đăng ký các node với hàm xử lý tương ứng
    graph.add_node(NODE_INTAKE,  intake_agent)
    graph.add_node(NODE_ERROR,   error_expert_agent)
    graph.add_node(NODE_DB,      db_expert_agent)
    graph.add_node(NODE_FEATURE, feature_expert_agent)
    graph.add_node(NODE_GENERAL, general_qa_agent)

    # Điểm bắt đầu: luôn đi qua IntakeNode trước
    graph.add_edge(START, NODE_INTAKE)

    # Điều hướng có điều kiện từ IntakeNode dựa vào category
    graph.add_conditional_edges(
        NODE_INTAKE,
        router_logic,
        {
            NODE_ERROR:   NODE_ERROR,
            NODE_DB:      NODE_DB,
            NODE_FEATURE: NODE_FEATURE,
            NODE_GENERAL: NODE_GENERAL,
        },
    )

    # Mọi Expert Node đều kết về END
    graph.add_edge(NODE_ERROR,   END)
    graph.add_edge(NODE_DB,      END)
    graph.add_edge(NODE_FEATURE, END)
    graph.add_edge(NODE_GENERAL, END)

    compiled = graph.compile()
    logger.info("LangGraph workflow đã compile thành công")
    return compiled


# Module-level singleton — import `app_graph` để chạy workflow
app_graph = build_graph()


# ── Convenience wrapper ───────────────────────────────────────────────────────

def run_pipeline(raw_email: str) -> AgentState:
    """
    Chạy toàn bộ pipeline từ email thô đến câu trả lời cuối cùng.

    Args:
        raw_email: Nội dung email/yêu cầu thô từ người dùng.

    Returns:
        AgentState cuối cùng sau khi tất cả nodes đã thực thi.

    Raises:
        ValueError: Nếu raw_email rỗng.
    """
    if not raw_email or not raw_email.strip():
        raise ValueError("raw_email không được để trống")

    initial_state: AgentState = {
        "raw_email": raw_email,
        "category": None,
        "search_keywords": [],
        "context": None,
        "final_response": None,
        "error_message": None,
        "metadata": {},
    }

    logger.info("Pipeline BẮT ĐẦU — độ dài input=%d ký tự", len(raw_email))
    final_state: AgentState = app_graph.invoke(initial_state)
    logger.info(
        "Pipeline KẾT THÚC — category=%s  phản hồi=%d ký tự",
        final_state.get("category"),
        len(final_state.get("final_response") or ""),
    )
    return final_state


# ── In kết quả đẹp ra terminal ────────────────────────────────────────────────

def _print_result(state: AgentState) -> None:
    """In kết quả pipeline theo định dạng dễ đọc trên terminal."""
    sep = "═" * 65
    thin = "─" * 65

    print(f"\n{sep}")
    print("  KẾT QUẢ XỬ LÝ — GIFT-SHOP RAG HARNESS")
    print(sep)

    print(f"\n{'PHÂN LOẠI':15}: {state.get('category', 'N/A').upper()}")
    print(f"{'TỪ KHÓA RAG':15}: {', '.join(state.get('search_keywords', []))}")

    meta = state.get("metadata") or {}
    if meta:
        agent = meta.get("expert_agent", meta.get("agent", "N/A"))
        model = meta.get("model", "N/A")
        elapsed = meta.get("elapsed_s", "N/A")
        chunks  = meta.get("chunks_retrieved", "N/A")
        rag_col = meta.get("rag_collection", "N/A")
        fallback = meta.get("fallback", False)
        print(f"{'AGENT':15}: {agent}  (model: {model})")
        print(f"{'THỜI GIAN':15}: {elapsed}s")
        print(f"{'RAG COLLECTION':15}: {rag_col}  ({chunks} chunks)")
        if fallback:
            print(f"{'CẢNH BÁO':15}: Dùng heuristic fallback (LLM không trả về JSON)")

    if state.get("error_message"):
        print(f"\n⚠  Lỗi ghi nhận: {state['error_message']}")

    print(f"\n{thin}")
    print("  NGỮ CẢNH TỪ KNOWLEDGE BASE (đã rút gọn)")
    print(thin)
    ctx = state.get("context") or "(không có)"
    # Hiển thị 600 ký tự đầu của context để preview
    ctx_preview = textwrap.shorten(ctx, width=600, placeholder="\n  [... còn nữa ...]")
    for line in ctx_preview.splitlines():
        print(f"  {line}")

    print(f"\n{sep}")
    print("  PHẢN HỒI CHUYÊN GIA (TIẾNG VIỆT)")
    print(sep)
    response = state.get("final_response") or "(không có phản hồi)"
    print(response)
    print(f"\n{sep}\n")
