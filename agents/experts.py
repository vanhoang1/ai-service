"""
agents/experts.py — Expert Agents cho Gift-Shop RAG Harness.

Routing:
  error_expert_agent      → source_code_collection  (stack trace / bug)
  db_expert_agent         → business_collection      (schema / migration)
  feature_expert_agent    → cả hai collection        (tính năng mới)
  general_qa_agent        → business_collection      (nghiệp vụ / hướng dẫn)

Tất cả agents trả lời NGẮN GỌN bằng tiếng Việt (tối đa 250 từ).
"""

import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from langsmith import traceable

from agents.state import AgentState

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from observability import get_current_trace
from llm_router import LLMRouter
from kb_registry import get_kb_instance

logger = logging.getLogger(__name__)

# Giá trị fallback cho logging/metadata — model thực tế đọc từ LLMRouter/config.yaml
_EXPERT_MODEL = LLMRouter.get_active_config().get("expert", {}).get("model", "qwen2.5:7b")


def _get_kb():
    """Trả về LocalKnowledgeBase singleton từ kb_registry (thread-safe, no race condition)."""
    return get_kb_instance(embedding_model="bge-m3")


def _get_llm():
    return LLMRouter.get("expert")


def _build_query(state: AgentState) -> str:
    kw    = " ".join(state.get("search_keywords", []))
    email = state.get("raw_email", "")[:200]
    return f"{kw} {email}".strip()


def _fmt_chunks(chunks: list[dict]) -> str:
    if not chunks:
        return "(Không tìm thấy ngữ cảnh liên quan)"
    parts = []
    for c in chunks:
        fname = c.get("metadata", {}).get("file_name", "?")
        score = c.get("score", 0)
        parts.append(f"[{fname} | rel:{score:.2f}]\n{c.get('content','').strip()}")
    return "\n\n".join(parts)


@traceable(name="RAG Query", run_type="retriever")
def _rag_query(collection: str, query: str, top_k: int) -> list[dict]:
    """
    Traceable RAG retrieval.
    Ưu tiên Parent-Child query để trả về ngữ cảnh đầy đủ cho LLM.
    """
    kb = _get_kb()
    # Dùng parent-child query nếu có parent docs trong store
    try:
        chunks = kb.query_knowledge_parent_context(collection, query, top_k=top_k)
    except Exception:
        chunks = kb.query_knowledge(collection, query, top_k=top_k)

    logger.info("RAG [%s] top_k=%d → %d chunks", collection, top_k, len(chunks))

    # Log vào observability trace nếu đang có trace context
    trace = get_current_trace()
    if trace:
        try:
            trace.mark_rag(collection, query, chunks)
        except Exception:
            pass

    return chunks


def _call_llm(messages: list, agent_name: str) -> str:
    """
    Gọi LLM đồng bộ.  Nếu đang trong async context, hàm này phải được bọc bằng
    `await loop.run_in_executor(None, _call_llm, messages, agent_name)` để không
    block event loop.  Các endpoint FastAPI hiện tại là sync def nên được FastAPI
    tự chạy trong thread pool — không block event loop.
    """
    t0 = time.perf_counter()
    try:
        r = _get_llm().invoke(messages)
        response = r.content if hasattr(r, "content") else str(r)

        # Log generation vào observability trace
        trace = get_current_trace()
        if trace:
            try:
                # Reconstruct prompt string từ messages list
                prompt_str = "\n".join(
                    f"[{role}] {content[:300]}"
                    for role, content in messages
                    if isinstance(content, str)
                )
                trace.mark_llm_response(
                    prompt=prompt_str,
                    response=response,
                    model=_EXPERT_MODEL,
                    elapsed_s=round(time.perf_counter() - t0, 3),
                    agent_name=agent_name,
                )
            except Exception:
                pass

        return response
    except Exception as e:
        logger.error("%s LLM thất bại: %s", agent_name, e)
        # Log error vào trace
        trace = get_current_trace()
        if trace:
            try:
                trace.mark_llm_response(
                    prompt="",
                    response=f"[ERROR] {e}",
                    model=_EXPERT_MODEL,
                    elapsed_s=round(time.perf_counter() - t0, 3),
                    agent_name=agent_name,
                )
            except Exception:
                pass
        return f"[Lỗi] {agent_name}: {e}"


# ── Yêu cầu chung về độ ngắn gọn ─────────────────────────────────────────────
_CONCISE_RULE = (
    "Trả lời bằng tiếng Việt. Ngắn gọn, tối đa 250 từ. "
    "Dùng bullet points khi liệt kê. Ưu tiên code/ví dụ cụ thể hơn giải thích dài."
)


# =============================================================================
# ERROR EXPERT
# =============================================================================

_ERROR_SYS = f"""\
Bạn là kỹ sư phân tích lỗi phần mềm. {_CONCISE_RULE}
Cấu trúc trả lời (3 phần ngắn):
1. **Nguyên nhân**: 1-2 câu xác định root cause.
2. **Sửa ngay**: Code patch cụ thể (nếu có từ ngữ cảnh).
3. **Phòng ngừa**: 1-2 bullet points.\
"""

def error_expert_agent(state: AgentState) -> dict:
    t = time.perf_counter()
    chunks = _rag_query("source_code", _build_query(state), top_k=3)
    ctx = _fmt_chunks(chunks)

    prompt = (
        f"**Báo lỗi:**\n{state.get('raw_email','')}\n\n"
        f"**Từ khóa:** {', '.join(state.get('search_keywords',[]))}\n\n"
        f"**Mã nguồn liên quan:**\n{ctx}"
    )
    response = _call_llm([("system", _ERROR_SYS), ("human", prompt)], "error_expert")
    elapsed = round(time.perf_counter() - t, 3)
    logger.info("error_expert XONG %.2fs, %d chunks", elapsed, len(chunks))
    return {
        "context": ctx,
        "final_response": response,
        "metadata": {
            **(state.get("metadata") or {}),
            "expert_agent": "error_expert",
            "model": _EXPERT_MODEL,
            "rag_collection": "source_code",
            "chunks_retrieved": len(chunks),
            "elapsed_s": elapsed,
        },
    }


# =============================================================================
# DB EXPERT
# =============================================================================

_DB_SYS = f"""\
Bạn là kiến trúc sư cơ sở dữ liệu. {_CONCISE_RULE}
Cấu trúc trả lời (3 phần ngắn):
1. **Thay đổi cần làm**: Schema/migration Prisma cụ thể.
2. **Tác động**: Bảng/code bị ảnh hưởng (bullet, tối đa 3 điểm).
3. **Rollback**: Lệnh hoàn tác nếu cần.\
"""

def db_expert_agent(state: AgentState) -> dict:
    t = time.perf_counter()
    chunks = _rag_query("business", _build_query(state), top_k=3)
    ctx = _fmt_chunks(chunks)

    prompt = (
        f"**Yêu cầu:**\n{state.get('raw_email','')}\n\n"
        f"**Từ khóa:** {', '.join(state.get('search_keywords',[]))}\n\n"
        f"**Schema & tài liệu liên quan:**\n{ctx}"
    )
    response = _call_llm([("system", _DB_SYS), ("human", prompt)], "db_expert")
    elapsed = round(time.perf_counter() - t, 3)
    logger.info("db_expert XONG %.2fs, %d chunks", elapsed, len(chunks))
    return {
        "context": ctx,
        "final_response": response,
        "metadata": {
            **(state.get("metadata") or {}),
            "expert_agent": "db_expert",
            "model": _EXPERT_MODEL,
            "rag_collection": "business",
            "chunks_retrieved": len(chunks),
            "elapsed_s": elapsed,
        },
    }


# =============================================================================
# FEATURE EXPERT
# =============================================================================

_FEATURE_SYS = f"""\
Bạn là kỹ sư full-stack tư vấn thiết kế tính năng. {_CONCISE_RULE}
Cấu trúc trả lời (3 phần ngắn):
1. **Tóm tắt yêu cầu**: 1-2 câu.
2. **Thiết kế kỹ thuật**: File/API/schema cần thay đổi (bullet).
3. **Code mẫu**: Đoạn TypeScript/Prisma theo pattern hiện tại.\
"""

def feature_expert_agent(state: AgentState) -> dict:
    t = time.perf_counter()
    q = _build_query(state)
    biz   = _rag_query("business",    q, top_k=2)
    code  = _rag_query("source_code", q, top_k=2)
    ctx   = _fmt_chunks(biz + code)

    prompt = (
        f"**Yêu cầu tính năng:**\n{state.get('raw_email','')}\n\n"
        f"**Từ khóa:** {', '.join(state.get('search_keywords',[]))}\n\n"
        f"**Ngữ cảnh hệ thống:**\n{ctx}"
    )
    response = _call_llm([("system", _FEATURE_SYS), ("human", prompt)], "feature_expert")
    elapsed = round(time.perf_counter() - t, 3)
    logger.info("feature_expert XONG %.2fs, %d chunks", elapsed, len(biz + code))
    return {
        "context": ctx,
        "final_response": response,
        "metadata": {
            **(state.get("metadata") or {}),
            "expert_agent": "feature_expert",
            "model": _EXPERT_MODEL,
            "rag_collection": "both",
            "chunks_retrieved": len(biz + code),
            "elapsed_s": elapsed,
        },
    }


# =============================================================================
# GENERAL Q&A — Nghiệp vụ / Hướng dẫn sử dụng
# =============================================================================

_GENERAL_SYS = f"""\
Bạn là trợ lý hỗ trợ nhân viên sử dụng hệ thống Shaddy POS Gift Shop. {_CONCISE_RULE}
Dựa vào tài liệu nghiệp vụ bên dưới, trả lời câu hỏi của người dùng.
Nếu tài liệu không đủ thông tin → thừa nhận thẳng thắn và hướng dẫn liên hệ quản lý.\
"""

def general_qa_agent(state: AgentState) -> dict:
    t = time.perf_counter()
    chunks = _rag_query("business", _build_query(state), top_k=4)
    ctx = _fmt_chunks(chunks)

    prompt = (
        f"**Câu hỏi:**\n{state.get('raw_email','')}\n\n"
        f"**Từ khóa:** {', '.join(state.get('search_keywords',[]))}\n\n"
        f"**Tài liệu nghiệp vụ:**\n{ctx}"
    )
    response = _call_llm([("system", _GENERAL_SYS), ("human", prompt)], "general_qa")
    elapsed = round(time.perf_counter() - t, 3)
    logger.info("general_qa XONG %.2fs, %d chunks", elapsed, len(chunks))
    return {
        "context": ctx,
        "final_response": response,
        "metadata": {
            **(state.get("metadata") or {}),
            "expert_agent": "general_qa",
            "model": _EXPERT_MODEL,
            "rag_collection": "business",
            "chunks_retrieved": len(chunks),
            "elapsed_s": elapsed,
        },
    }
