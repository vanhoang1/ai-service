"""
agents/intake.py — Intake / Triage Agent.

Nhiệm vụ:
  1. Đọc raw_email từ AgentState.
  2. Gửi prompt ép model chỉ trả về JSON thuần túy tới hermes3:8b.
  3. Parse kết quả thành (category, search_keywords) với 3 lớp phòng thủ.
  4. Cập nhật AgentState — router đọc `category` để điều hướng tiếp theo.

Chiến lược xử lý JSON robust:
  - Lớp 1: json.loads trực tiếp trên chuỗi đã strip.
  - Lớp 2: Loại bỏ markdown fences (```json...```) rồi parse lại.
  - Lớp 3: Regex tìm khối {...} đầu tiên trong output.
  - Fallback: Quét từ khóa heuristic nếu tất cả lớp trên thất bại.
  → Node này KHÔNG BAO GIỜ raise exception — luôn trả về state hợp lệ.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from langsmith import traceable

from agents.state import AgentState, Category
from core.ai_gateway import get_ai_gateway as _get_gateway

logger = logging.getLogger(__name__)

# ── Cấu hình model ────────────────────────────────────────────────────────────
# Giá trị mặc định chỉ dùng cho logging/metadata — model thực tế đọc từ AIGateway
_INTAKE_MODEL = _get_gateway().get_active_config().get("intake", {}).get("model", "hermes3:8b")

# ── System Prompt ─────────────────────────────────────────────────────────────
# Viết bằng tiếng Anh để model hiểu instruction chính xác nhất.
# Dùng few-shot example để dẫn dắt format JSON.
_SYSTEM_PROMPT = """\
You are a triage assistant for a technical support system.
Your ONLY job is to analyze the input text and output a single JSON object.
You MUST NOT output anything else — no explanation, no markdown, no code fences.

CLASSIFICATION RULES:
- "error"       → bug report, exception, stack trace, crash, TypeError, system failure, lỗi hệ thống
- "database"    → DB schema change, SQL query, migration, table design, data integrity, cơ sở dữ liệu
- "new_feature" → feature request, new functionality, enhancement, improvement, yêu cầu tính năng mới
- "general"     → how-to questions, operational guidance, business process questions, usage guides,
                  hỏi cách dùng, quy trình nghiệp vụ, hướng dẫn sử dụng, giải thích tính năng

KEYWORD RULES:
- Extract 3–7 specific terms (function names, file paths, error types, table names, feature names)
- NO generic words like: "system", "help", "issue", "please", "urgent"

OUTPUT FORMAT (EXACTLY this shape, nothing else):
{"category": "<error|database|new_feature|general>", "keywords": ["kw1", "kw2", "kw3"]}

EXAMPLES:
Input: "TypeError in orders.ts line 45 createOrder function"
Output: {"category": "error", "keywords": ["TypeError", "orders.ts", "createOrder"]}

Input: "Need to add discount_code column to orders table"
Output: {"category": "database", "keywords": ["discount_code", "orders", "ALTER TABLE", "migration"]}

Input: "Làm thế nào để tạo đơn hàng POS?"
Output: {"category": "general", "keywords": ["đơn hàng POS", "tạo đơn", "bán hàng"]}

Input: "Quy trình mở ca làm việc như thế nào?"
Output: {"category": "general", "keywords": ["ca làm việc", "mở ca", "shift"]}
"""

# ── Heuristic signals cho fallback ────────────────────────────────────────────
_ERROR_SIGNALS = frozenset([
    "error", "exception", "traceback", "crash", "bug", "fail", "undefined",
    "lỗi", "sự cố", "không hoạt động", "crash", "stack trace", "typeerror",
])
_DB_SIGNALS = frozenset([
    "database", "db", "sql", "schema", "migration", "table", "query", "column",
    "cơ sở dữ liệu", "bảng", "trường dữ liệu", "prisma", "alter", "index",
])


def _heuristic_category(text: str) -> Category:
    """Phân loại dự phòng bằng quét từ khóa khi LLM không trả về JSON hợp lệ."""
    lower = text.lower()
    tokens = set(re.findall(r"\b\w+\b", lower))
    if tokens & _ERROR_SIGNALS:
        return "error"
    if tokens & _DB_SIGNALS:
        return "database"
    return "new_feature"


def _heuristic_keywords(text: str, n: int = 5) -> list[str]:
    """Trích xuất từ khóa dự phòng: ưu tiên camelCase, snake_case, PascalCase."""
    candidates = re.findall(r"\b[A-Za-z][a-zA-Z0-9_]{2,}\b", text)
    stopwords = {"the", "and", "for", "that", "with", "this", "from", "are", "was"}
    seen: set[str] = set()
    result: list[str] = []
    for c in candidates:
        lc = c.lower()
        if lc not in seen and lc not in stopwords:
            seen.add(lc)
            result.append(c)
        if len(result) >= n:
            break
    return result


# ── 3 lớp parse JSON ──────────────────────────────────────────────────────────

def _parse_llm_json(raw: str) -> dict[str, Any]:
    """
    Cố gắng parse JSON từ output LLM theo 3 chiến lược:
      1. json.loads trực tiếp (model tuân thủ đúng).
      2. Strip markdown fences rồi parse (model bọc thêm ```json).
      3. Regex tìm khối {...} đầu tiên (model thêm text trước/sau JSON).
    Raise ValueError nếu tất cả thất bại.
    """
    stripped = raw.strip()

    # Chiến lược 1: parse trực tiếp
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Chiến lược 2: bỏ markdown fences (```json...``` hoặc ```...```)
    no_fence = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.MULTILINE).strip()
    try:
        return json.loads(no_fence)
    except json.JSONDecodeError:
        pass

    # Chiến lược 3: extract khối JSON đầu tiên bằng regex
    match = re.search(r"\{[^{}]*\}", stripped, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Không tìm được JSON hợp lệ trong output: {stripped[:200]!r}")


def _validate_parsed(data: dict[str, Any]) -> tuple[Category, list[str]]:
    """Kiểm tra và ép kiểu dict đã parse thành (category, keywords)."""
    raw_cat = str(data.get("category", "")).strip().lower()
    category: Category = (
        raw_cat  # type: ignore[assignment]
        if raw_cat in ("error", "database", "new_feature", "general")
        else "new_feature"
    )

    raw_kw = data.get("keywords", [])
    if isinstance(raw_kw, list):
        keywords = [str(k).strip() for k in raw_kw if str(k).strip()][:10]
    else:
        keywords = []

    return category, keywords


# ── Main agent function ───────────────────────────────────────────────────────

@traceable(name="IntakeAgent / Triage", run_type="chain")
def intake_agent(state: AgentState) -> dict:
    """
    LangGraph node: Phân loại email và trích xuất từ khóa kỹ thuật.

    Input state fields:  raw_email
    Output state fields: category, search_keywords, error_message, metadata

    Không bao giờ raise exception — luôn trả về state hợp lệ dù LLM thất bại.
    """
    raw_email: str = state.get("raw_email", "")

    # Trường hợp đặc biệt: email rỗng
    if not raw_email.strip():
        logger.warning("intake_agent nhận email rỗng")
        return {
            "category": "new_feature",
            "search_keywords": [],
            "error_message": "Email đầu vào rỗng",
            "metadata": {"agent": "intake_agent", "fallback": "empty_input"},
        }

    t_start = time.perf_counter()
    logger.info("intake_agent BẮT ĐẦU — độ dài email=%d ký tự", len(raw_email))

    # Giới hạn 3000 ký tự để tránh tràn context window của model nhỏ
    email_excerpt = raw_email[:3000]

    # ── Gọi LLM ──────────────────────────────────────────────────────────────
    llm_output: str | None = None
    llm_error: str | None = None

    try:
        llm = _get_gateway().get_llm("intake")
        messages = [
            ("system", _SYSTEM_PROMPT),
            ("human", f"Phân tích email sau và trả về JSON:\n\n{email_excerpt}"),
        ]
        response = llm.invoke(messages)
        llm_output = response.content if hasattr(response, "content") else str(response)
        logger.debug("intake_agent raw LLM output: %s", (llm_output or "")[:300])

    except Exception as exc:
        llm_error = str(exc)
        logger.error("intake_agent LLM call thất bại: %s", exc)

    # ── Parse output ──────────────────────────────────────────────────────────
    if llm_output:
        try:
            parsed = _parse_llm_json(llm_output)
            category, keywords = _validate_parsed(parsed)
            elapsed = round(time.perf_counter() - t_start, 3)
            logger.info(
                "intake_agent THÀNH CÔNG — category=%s  keywords=%s  (%.2fs)",
                category, keywords, elapsed,
            )
            return {
                "category": category,
                "search_keywords": keywords,
                "error_message": None,
                "metadata": {
                    "agent": "intake_agent",
                    "model": _INTAKE_MODEL,
                    "elapsed_s": elapsed,
                    "fallback": False,
                },
            }
        except (ValueError, KeyError, TypeError) as parse_exc:
            logger.warning("intake_agent parse JSON thất bại (%s) — dùng heuristic", parse_exc)
            llm_error = str(parse_exc)

    # ── Heuristic fallback ────────────────────────────────────────────────────
    category = _heuristic_category(raw_email)
    keywords = _heuristic_keywords(raw_email)
    elapsed = round(time.perf_counter() - t_start, 3)
    logger.info(
        "intake_agent FALLBACK — category=%s  keywords=%s  (%.2fs)",
        category, keywords, elapsed,
    )
    return {
        "category": category,
        "search_keywords": keywords,
        "error_message": llm_error,
        "metadata": {
            "agent": "intake_agent",
            "model": _INTAKE_MODEL,
            "elapsed_s": elapsed,
            "fallback": True,
        },
    }
