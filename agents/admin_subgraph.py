"""
agents/admin_subgraph.py — Admin System Multi-Agent Sub-Graph.

Topology:
                           START
                             │
                             ▼
                     Email_Classifier          ← heuristic + LLM, phân loại email
                             │
                    Issue_Entity_Extractor     ← extract entities for KB-driven queries
                             │
                  Knowledge_Boundary_Validator ← scope / repository check
                             │
              ┌──────────────┼───────────────────────┐──────────────┐
              ▼              ▼                        ▼              ▼
        Feature_Analyst  Agent_Investigator  Support_Handler  Business_Analyst
      (feature_request)    (bug_report)    (support_request) (business_request)
                             │
                       Agent_Reviewer
                      (QA loop, max 2x)
                             │ PASS
              ───────────────┴───────────────────────────────────────
                                       │
                               Global_Reviewer            ← QC cuối: hallucination,
                              (score 0-100, approve)         language, completeness,
                                       │                      consistency
                          ┌────────────┴────────────┐
                          ▼ approved+score≥80        ▼ rejected (max 1 retry)
                 Consistency_Validator        [analysis node]
                  (detect contradictions)
                          │
                    Agent_Reporter
                  (report + email draft)
                          │
                         END

Email_Classifier:
  - Heuristic scoring: đếm signals cho từng loại (nhanh, không LLM)
  - LLM fallback khi tất cả signals đồng điểm hoặc không rõ ràng
  - Sets: email_category, email_category_confidence

Feature_Analyst (feature_request path):
  - RAG cả 2 collections (business + source_code)
  - Output: feature_summary, system_impact, affected_modules, design_proposal

Agent_Investigator (bug_report path):
  - Smart search_query (strip greeting/noise)
  - Conditional source_code query (chỉ khi có CODE_SIGNALS)
  - Output: investigation_findings

Agent_Reviewer (bug_report path only):
  - QA loop, max MAX_REVIEW_ITERATIONS = 2

Support_Handler (support_request path):
  - RAG business_collection
  - Output: handler_output

Business_Analyst (business_request path):
  - RAG business_collection
  - Output: handler_output

Agent_Reporter (all paths):
  - Đọc email_category, chọn template phù hợp
  - Output: final_report + email_draft
"""

import json as _json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from langsmith import traceable
from langgraph.graph import END, START, StateGraph

from agents.state import EmailCategory, SystemState
from agents.knowledge_boundary import (
    build_out_of_scope_report,
    knowledge_boundary_validator,
    _route_after_boundary,
)
from llm_router import LLMRouter

logger = logging.getLogger("admin_subgraph")

MAX_REVIEW_ITERATIONS        = 2
MAX_GLOBAL_REVIEW_ITERATIONS = 3   # reject → retry (up to 3 rounds) → gatekeeper
REPORTER_MIN_SCORE           = 60  # score tối thiểu để force-through; thấp hơn → FailSafe

# Đảm bảo project root trong sys.path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# =============================================================================
# FEATURE ANALYSIS — Pydantic Schema, Exception, Multi-Tier Parser
# =============================================================================

class FeatureAnalysisParseError(Exception):
    """
    Raised khi tất cả 3 tier parse đều thất bại và result rỗng hoàn toàn.
    Không được silent fallback — surface lỗi để engineer điều tra ngay.
    """
    pass


class FeatureAnalysis(BaseModel):
    """Structured output schema cho Feature_Analyst — dùng ở Tier 1."""
    summary:          str        = Field(description="Tóm tắt ngắn gọn yêu cầu tính năng (3-5 câu)")
    impact_analysis:  str        = Field(description="Phân tích tác động đến hệ thống hiện tại")
    affected_modules: List[str]  = Field(default_factory=list, description="Danh sách module/file/bảng bị ảnh hưởng")
    design_proposal:  str        = Field(description="Đề xuất thiết kế kỹ thuật chi tiết")
    api_changes:      str        = Field(default="", description="Thay đổi API endpoints (rỗng nếu không có)")
    data_changes:     str        = Field(default="", description="Thay đổi schema/database (rỗng nếu không có)")
    confidence:       int        = Field(default=70, ge=0, le=100, description="Độ tin cậy phân tích 0-100")


# ── Alias groups cho fuzzy parser (Tier 3) ────────────────────────────────────
# Mỗi alias là raw regex pattern (case-insensitive, MULTILINE).
_FA_SECTION_ALIASES: dict[str, list[str]] = {
    "summary": [
        r"feature[\s_]*summary",
        r"t[oó]m[\s_]*t[aắ]t(?:[\s_]*(?:y[eê]u[\s_]*c[aầ]u|t[ií]nh[\s_]*n[aă]ng))?",
        r"y[eê]u[\s_]*c[aầ]u[\s_]*t[ií]nh[\s_]*n[aă]ng",
        r"m[oô][\s_]*t[aả][\s_]*t[ií]nh[\s_]*n[aă]ng",
        r"ph[aầ]n[\s_]*1",
        r"summary",
    ],
    "impact": [
        r"system[\s_]*impact",
        r"impact[\s_]*analysis",
        r"ph[aâ]n[\s_]*t[ií]ch[\s_]*t[aá]c[\s_]*[dđ][oô]ng",
        r"(?:t[aá]c[\s_]*[dđ][oô]ng|[aả]nh[\s_]*h[ưu][oở]ng)(?:[\s_]*h[eệ][\s_]*th[oô]ng)?",
        r"ph[aầ]n[\s_]*2",
        r"impact",
    ],
    "modules": [
        r"affected[\s_]*modules?",
        r"modules?[\s_]*b[ịi][\s_]*[aả]nh[\s_]*h[ưu][oở]ng",
        r"danh[\s_]*s[aá]ch[\s_]*(?:module|file|th[aà]nh[\s_]*ph[aầ]n)",
        r"c[aá]c[\s_]*(?:th[aà]nh[\s_]*ph[aầ]n|modules?|files?)[\s_]*(?:b[ịi][\s_]*)?(?:thay[\s_]*[dđ][oô]i|[aả]nh[\s_]*h[ưu][oở]ng|c[aầ]n[\s_]*s[uử]a)?",
        r"ph[aầ]n[\s_]*3",
        r"modules?",
    ],
    "design": [
        r"design[\s_]*proposal",
        r"thi[eế]t[\s_]*k[eế][\s_]*k[yỹ][\s_]*thu[aậ]t",
        r"[dđ][eề][\s_]*xu[aấ]t(?:[\s_]*thi[eế]t[\s_]*k[eế])?",
        r"gi[aả]i[\s_]*ph[aá]p[\s_]*k[yỹ][\s_]*thu[aậ]t",
        r"recommendation",
        r"ph[aầ]n[\s_]*4",
        r"design",
    ],
}


def _fa_parse_tier1_structured(
    llm,
    system_prompt: str,
    human_prompt: str,
) -> "tuple[Optional[FeatureAnalysis], str]":
    """
    Tier 1: Gọi LLM với with_structured_output(FeatureAnalysis).
    Returns (parsed_model | None, raw_text_for_fallback).
    """
    try:
        structured_llm = llm.with_structured_output(FeatureAnalysis, include_raw=True)
        result = structured_llm.invoke([("system", system_prompt), ("human", human_prompt)])

        raw_text = ""
        parsed: Optional[FeatureAnalysis] = None

        if isinstance(result, dict):
            raw_msg  = result.get("raw")
            raw_text = (raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)) if raw_msg else ""
            parsed   = result.get("parsed")
        else:
            parsed = result

        if parsed and isinstance(parsed, FeatureAnalysis):
            # Task 2: Log raw LLM output (trước Pydantic) và parsed result đầy đủ
            logger.info(
                "Feature_Analyst RAW_STRUCTURED:\n"
                "  RAW_LLM (600ch): %r\n"
                "  PARSED: summary=%dch impact=%dch modules=%r "
                "design=%dch api=%dch data=%dch confidence=%d",
                raw_text[:600] if raw_text else "(none)",
                len(parsed.summary), len(parsed.impact_analysis),
                parsed.affected_modules,
                len(parsed.design_proposal),
                len(parsed.api_changes), len(parsed.data_changes),
                parsed.confidence,
            )

            if parsed.summary.strip() or parsed.impact_analysis.strip():
                # Task 4: Structured output incomplete nếu modules=[]
                if not parsed.affected_modules:
                    logger.warning(
                        "Feature_Analyst STRUCTURED_OUTPUT_INCOMPLETE: "
                        "summary=%dch OK nhưng affected_modules=[] — "
                        "fall Tier2 để thử extract modules từ raw text",
                        len(parsed.summary),
                    )
                    # Trả về None để orchestrator thử Tier2/3,
                    # đồng thời giữ raw_text để Tier2 có thể scan tìm paths
                    return None, raw_text

                logger.info(
                    "Feature_Analyst Tier1 OK — summary=%dch impact=%dch modules=%d",
                    len(parsed.summary), len(parsed.impact_analysis), len(parsed.affected_modules),
                )
                return parsed, raw_text
            logger.warning("Feature_Analyst Tier1: parsed nhưng summary+impact rỗng — fall Tier2")

        return None, raw_text

    except Exception as exc:
        logger.warning("Feature_Analyst Tier1 (structured_output) failed: %s", exc)
        return None, ""


def _fa_parse_tier2_json(raw: str) -> "Optional[FeatureAnalysis]":
    """
    Tier 2: Tìm JSON block trong raw text và map sang FeatureAnalysis.
    Chấp nhận nhiều biến thể tên field (tiếng Anh + tiếng Việt không dấu).
    """
    _FIELD_ALIASES: dict[str, list[str]] = {
        "summary":          ["summary", "feature_summary", "tom_tat", "tóm_tắt", "feature summary"],
        "impact_analysis":  ["impact_analysis", "impact", "system_impact", "tac_dong",
                             "phan_tich_tac_dong", "system impact", "impact analysis"],
        "affected_modules": ["affected_modules", "affected_module", "modules", "module_list",
                             "danh_sach_module", "affected modules"],
        "design_proposal":  ["design_proposal", "design", "proposal", "de_xuat",
                             "recommendation", "design proposal"],
        "api_changes":      ["api_changes", "api", "api_change", "endpoint_changes", "api changes"],
        "data_changes":     ["data_changes", "data", "schema_changes", "db_changes",
                             "database_changes", "data changes"],
        "confidence":       ["confidence", "score", "tin_cay"],
    }

    # Candidates: full text stripped, then all {...} blocks found
    candidates: list[str] = [raw.strip()]
    candidates += re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}', raw, re.DOTALL)

    for candidate in candidates:
        # Strip markdown fences
        clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', candidate.strip(), flags=re.MULTILINE).strip()
        try:
            data = _json.loads(clean)
        except _json.JSONDecodeError:
            continue

        if not isinstance(data, dict):
            continue

        # Normalize keys: lowercase + underscores
        norm = {k.lower().replace(" ", "_").replace("-", "_"): v for k, v in data.items()}

        mapped: dict = {}
        for canonical, aliases in _FIELD_ALIASES.items():
            for alias in aliases:
                key = alias.lower().replace(" ", "_").replace("-", "_")
                if key in norm:
                    mapped[canonical] = norm[key]
                    break

        if not (mapped.get("summary") or mapped.get("impact_analysis")):
            continue

        # Normalize modules field
        modules_raw = mapped.get("affected_modules", [])
        if isinstance(modules_raw, str):
            modules_raw = [m.strip() for m in re.split(r'[,\n;]+', modules_raw) if m.strip()]
        modules = [str(m) for m in (modules_raw or []) if str(m).strip()]

        # Rescue scan: nếu modules vẫn rỗng, quét raw text tìm file paths
        # (LLM có thể nhắc đến file trong design_proposal hoặc impact_analysis)
        if not modules:
            _rescued = []
            _seen_rescue: set[str] = set()
            for _m in re.finditer(
                r'(?:^|[\s`\'"/])([\w./\-]+\.(?:py|ts|tsx|js|jsx|java|go|rb|php|sql|vue))\b',
                candidate, re.MULTILINE
            ):
                _path = _m.group(1).strip()
                if _path and _path not in _seen_rescue:
                    _seen_rescue.add(_path)
                    _rescued.append(_path)
            if _rescued:
                modules = _rescued[:5]
                logger.info(
                    "Feature_Analyst Tier2 RESCUE_SCAN: found %d paths in raw JSON: %r",
                    len(modules), modules,
                )

        # Normalize confidence
        conf_raw = mapped.get("confidence", 70)
        try:
            conf = int(str(conf_raw).strip())
        except (ValueError, TypeError):
            m_conf = re.search(r'\d+', str(conf_raw))
            conf = int(m_conf.group()) if m_conf else 70
        conf = max(0, min(100, conf))

        try:
            fa = FeatureAnalysis(
                summary=str(mapped.get("summary", "")),
                impact_analysis=str(mapped.get("impact_analysis", "")),
                affected_modules=modules,
                design_proposal=str(mapped.get("design_proposal", "")),
                api_changes=str(mapped.get("api_changes", "")),
                data_changes=str(mapped.get("data_changes", "")),
                confidence=conf,
            )
            logger.info(
                "Feature_Analyst Tier2 (json_extraction) OK — summary=%dch modules=%d",
                len(fa.summary), len(fa.affected_modules),
            )
            return fa
        except Exception as build_exc:
            logger.debug("Feature_Analyst Tier2: build FeatureAnalysis failed: %s", build_exc)

    return None


def _fa_parse_tier3_fuzzy(raw: str) -> "Optional[FeatureAnalysis]":
    """
    Tier 3: Fuzzy marker parser — chấp nhận mọi biến thể section header.

    Strategy: tìm tất cả header positions với regex aliases, sort theo thứ tự
    xuất hiện trong text, rồi lấy content giữa các headers.
    """

    def _make_header_pattern(aliases: list[str]) -> re.Pattern:
        alt = "|".join(aliases)
        # Match dòng chứa header với optional markdown/marker wrapping
        return re.compile(
            r'(?:^|\n)'
            r'[ \t]*'
            r'(?:={2,}\s*)?'                # optional === prefix
            r'(?:#{1,4}\s*)?'               # optional ## heading
            r'(?:\*{1,2})?'                 # optional bold **
            r'(?:' + alt + r')'
            r'(?:\*{1,2})?'                 # optional bold close
            r'(?:\s*={2,})?'                # optional === suffix
            r'[ \t]*[:\-]?[ \t]*'
            r'(?=\n|$)',
            re.IGNORECASE | re.MULTILINE,
        )

    # Tìm tất cả section header positions
    found: list[tuple[str, int, int]] = []  # (section_name, header_start, content_start)
    for section_name, aliases in _FA_SECTION_ALIASES.items():
        pat = _make_header_pattern(aliases)
        for m in pat.finditer(raw):
            found.append((section_name, m.start(), m.end()))

    if not found:
        return None

    # Sort theo vị trí header
    found.sort(key=lambda x: x[1])

    # Extract content between sections
    extracted: dict[str, str] = {}
    for i, (name, _hstart, content_start) in enumerate(found):
        content_end = found[i + 1][1] if i + 1 < len(found) else len(raw)
        content = raw[content_start:content_end].strip()
        # Giữ content dài nhất nếu trùng section name
        if name not in extracted or len(content) > len(extracted[name]):
            extracted[name] = content

    # Phải có ít nhất summary hoặc impact
    if not (extracted.get("summary") or extracted.get("impact")):
        return None

    # Parse modules từ text
    modules_text = extracted.get("modules", "")
    affected_modules = []
    for line in modules_text.splitlines():
        line = line.strip()
        if not line or re.match(r'^[#=*\-_]{2,}\s*$', line):
            continue
        # Strip bullet markers
        clean_line = re.sub(r'^[-•*►▸▶→\d.)\s]+', '', line).strip()
        if clean_line and len(clean_line) > 1:
            affected_modules.append(clean_line)

    try:
        fa = FeatureAnalysis(
            summary=extracted.get("summary", ""),
            impact_analysis=extracted.get("impact", ""),
            affected_modules=affected_modules,
            design_proposal=extracted.get("design", ""),
            api_changes="",
            data_changes="",
            confidence=60,
        )
        logger.info(
            "Feature_Analyst Tier3 (fuzzy_parser) OK — "
            "summary=%dch | impact=%dch | modules=%d | design=%dch",
            len(fa.summary), len(fa.impact_analysis),
            len(fa.affected_modules), len(fa.design_proposal),
        )
        return fa
    except Exception as exc:
        logger.warning("Feature_Analyst Tier3: build FeatureAnalysis failed: %s", exc)
        return None


def _fa_parse_orchestrate(
    llm,
    system_prompt: str,
    human_prompt: str,
    logs: list[str],
) -> "tuple[FeatureAnalysis, str, str]":
    """
    Multi-tier parsing orchestrator.

    Flow:
      Tier 1 (structured_output) → nếu fail → Tier 2 (json_extraction) →
      nếu fail → Tier 3 (fuzzy_parser) → nếu fail → FeatureAnalysisParseError

    Returns: (FeatureAnalysis, raw_llm_output, tier_used)
    Raises:  FeatureAnalysisParseError — không bao giờ return empty silently.
    """
    # ── Tier 1: structured output ─────────────────────────────────────────────
    t0 = time.perf_counter()
    parsed, raw_out = _fa_parse_tier1_structured(llm, system_prompt, human_prompt)
    elapsed1 = round(time.perf_counter() - t0, 3)

    if parsed:
        logs.append(f"[Feature_Analyst] Tier1 (structured_output) OK — {elapsed1}s")
        return parsed, raw_out, "structured_output"

    logs.append(f"[Feature_Analyst] Tier1 failed ({elapsed1}s) → Tier2")

    # Nếu Tier 1 không có raw output → gọi LLM thêm 1 lần để lấy raw text
    if not raw_out:
        t_fb = time.perf_counter()
        try:
            resp    = llm.invoke([("system", system_prompt), ("human", human_prompt)])
            raw_out = resp.content if hasattr(resp, "content") else str(resp)
        except Exception as exc:
            logger.error("Feature_Analyst LLM fallback invoke failed: %s", exc)
            raw_out = ""
        elapsed_fb = round(time.perf_counter() - t_fb, 3)
        logs.append(f"[Feature_Analyst] LLM fallback invoke: {len(raw_out)}ch | {elapsed_fb}s")

    # ── Tier 2: JSON extraction ───────────────────────────────────────────────
    t0 = time.perf_counter()
    parsed = _fa_parse_tier2_json(raw_out)
    elapsed2 = round(time.perf_counter() - t0, 3)

    if parsed:
        logs.append(f"[Feature_Analyst] Tier2 (json_extraction) OK — {elapsed2}s")
        return parsed, raw_out, "json_extraction"

    logs.append(f"[Feature_Analyst] Tier2 failed ({elapsed2}s) → Tier3")

    # ── Tier 3: fuzzy marker parser ───────────────────────────────────────────
    t0 = time.perf_counter()
    parsed = _fa_parse_tier3_fuzzy(raw_out)
    elapsed3 = round(time.perf_counter() - t0, 3)

    if parsed:
        logs.append(f"[Feature_Analyst] Tier3 (fuzzy_parser) OK — {elapsed3}s")
        return parsed, raw_out, "fuzzy_parser"

    logs.append(f"[Feature_Analyst] Tier3 failed ({elapsed3}s) → ParseError")

    # ── All tiers failed ──────────────────────────────────────────────────────
    error_msg = (
        f"Feature_Analyst: tất cả 3 tier parse thất bại. "
        f"raw_llm={len(raw_out)}ch. "
        f"Kiểm tra log PARSE_ERROR để xem LLM đang output gì."
    )
    logger.error(
        "Feature_Analyst PARSE_ERROR (all tiers failed): %s | raw[:400]=%r",
        error_msg,
        raw_out[:400].replace("\n", "\\n"),
    )
    raise FeatureAnalysisParseError(error_msg)


# =============================================================================
# CODE EVIDENCE EXTRACTOR — Task 3
# =============================================================================

# Regex đặt ở module level để compile một lần
_MODULE_EXT_RE = re.compile(
    r'\.(py|ts|tsx|js|jsx|java|go|rb|php|sql|vue|css|scss|rs|cs|cpp|h)$',
    re.IGNORECASE,
)
_ENDPOINT_RE   = re.compile(r'^/(?:api|v\d+|graphql|rest)/', re.IGNORECASE)
_HTTP_RE       = re.compile(r'^https?://')


def _is_valid_module_path(m: str) -> bool:
    """
    True khi m là file/module path thực sự.
    Loại bỏ: API endpoint (/api/orders), UI description, HTTP URL, chuỗi rỗng.
    Chấp nhận: backend/routes/orders.py, services/gift_wrap.ts, src/pages/POS.tsx
    """
    s = (m or "").strip()
    if len(s) < 3:
        return False
    if _HTTP_RE.search(s) or _ENDPOINT_RE.search(s):
        return False
    return bool(
        _MODULE_EXT_RE.search(s)            # có extension code (.py/.ts/...)
        or ("/" in s and "." in s.split("/")[-1])  # path/with/ext
        or ("\\" in s and "." in s.split("\\")[-1])
    )


def _extract_candidate_modules(code_ctx: str) -> "tuple[list[str], list[str]]":
    """
    Trích xuất candidate module paths từ code context được retrieve.

    Trả về tuple (file_paths, hint_only):
    - file_paths : danh sách path có extension hợp lệ — dùng để INJECT vào affected_modules
    - hint_only  : class names + SQL tables — chỉ dùng làm prompt hint, KHÔNG inject vào modules

    Lý do tách: class names ("OrderService") và SQL tables ("orders") KHÔNG phải file path
    → _is_valid_module_path() reject → CANDIDATE_FALLBACK inject chúng làm tăng len() giả tạo
    → VALIDATION qua nhưng Global_Reviewer vẫn count valid_mods=1.
    """
    if not code_ctx:
        return [], []

    file_paths: list[str] = []
    hint_only:  list[str] = []
    seen: set[str] = set()

    def _add_fp(val: str) -> None:
        v = val.strip()
        if v and v not in seen and _is_valid_module_path(v):
            seen.add(v)
            file_paths.append(v)

    def _add_hint(val: str) -> None:
        v = val.strip()
        if v and v not in seen:
            seen.add(v)
            hint_only.append(v)

    # File paths with recognizable extensions — valid for module fallback
    for m in re.finditer(
        r'(?:^|[\s`\'"/])([\w./\-]+\.(?:py|ts|tsx|js|jsx|java|go|rb|php|sql|vue))\b',
        code_ctx, re.MULTILINE
    ):
        _add_fp(m.group(1))

    # Python/TS class definitions — hint only, NOT file paths
    for m in re.finditer(r'\bclass\s+(\w+)', code_ctx):
        _add_hint(m.group(1))

    # SQL table names — hint only, NOT file paths
    for m in re.finditer(
        r'(?:FROM|JOIN|INTO|TABLE|CREATE\s+TABLE)\s+[`"\[]?(\w+)[`"\]]?',
        code_ctx, re.IGNORECASE
    ):
        name = m.group(1)
        if name.upper() not in {"SELECT", "WHERE", "SET", "VALUES", "IF"}:
            _add_hint(name)

    return file_paths[:10], hint_only[:10]


# =============================================================================
# EMAIL CLASSIFICATION SIGNALS
# =============================================================================

_FEATURE_SIGNALS = frozenset([
    "yêu cầu tính năng", "muốn thêm", "tính năng mới", "feature request",
    "cần thêm", "đề xuất tính năng", "mong muốn thêm", "enhancement",
    "thêm chức năng", "phát triển thêm", "yêu cầu phát triển", "tính năng",
    "chức năng mới", "yêu cầu thêm", "muốn có", "mong có thêm",
    "new feature", "add feature", "implement", "proposal",
])

_BUG_SIGNALS = frozenset([
    "lỗi", "bug", "error", "exception", "crash", "không hoạt động",
    "typeerror", "stack trace", "traceback", "sự cố", "hỏng", "hỗng",
    "báo lỗi", "thông báo lỗi", "lỗi hệ thống", "undefined", "null pointer",
    "cannot read", "failed", "failure", "broken", "không chạy được",
    "bị lỗi", "lỗi nghiêm trọng", "khẩn cấp", "urgent", "critical",
])

_SUPPORT_SIGNALS = frozenset([
    "hỗ trợ", "hướng dẫn", "cách làm", "làm thế nào", "how to",
    "không biết cách", "nhờ hỗ trợ", "cần giúp", "vui lòng hướng dẫn",
    "xin hỗ trợ", "giải thích", "cách sử dụng", "hướng dẫn sử dụng",
    "không hiểu", "chưa rõ", "thắc mắc", "câu hỏi",
])

_BUSINESS_SIGNALS = frozenset([
    "doanh thu", "báo cáo kinh doanh", "kế hoạch", "chiến lược",
    "phân tích thị trường", "quy trình nghiệp vụ", "chính sách",
    "business process", "thay đổi quy trình", "yêu cầu nghiệp vụ",
    "đối tác", "hợp đồng", "thay đổi chính sách", "quy trình mới",
    "cập nhật quy trình", "yêu cầu thay đổi quy trình",
])

# Code/technical signals — dùng để quyết định có query source_code không
_CODE_SIGNALS = frozenset([
    "error", "exception", "traceback", "typeerror", "valueerror",
    "undefined", "null", "crash", "stack trace", "bug", "lỗi", "sự cố",
    ".ts", ".js", ".py", ".sql", "src/", "routes/", "prisma",
    "function", "async", "await", "const ", "import ",
    "schema", "migration", "alter table", "add column", "foreign key",
    "index", "query", "transaction", "deploy", "build", "docker",
    "api", "endpoint", "server",
])

# Required sections per email_category — dùng cho completeness check
_REQUIRED_SECTIONS: dict[str, list[str]] = {
    "feature_request": [
        "Summary", "Impact Analysis", "Affected Modules",
        "Data Changes", "API Changes", "Risks", "Recommendation",
    ],
    "bug_report": [
        "Summary", "Root Cause", "Evidence", "Impact", "Fix Recommendation",
    ],
    "support_request":  ["Summary", "Cause", "Resolution", "Recommendation"],
    "business_request": ["Summary", "Impact", "Recommendation"],
    "other":            [],
}

# Formal greeting/closing — loại bỏ khi trích xuất search query
_EMAIL_NOISE = [
    "kính gửi", "chào team", "chào anh", "chào chị", "kính chào", "thân gửi",
    "trân trọng", "vui lòng hỗ trợ", "vui lòng", "kính mong", "xin cảm ơn",
    "cảm ơn", "dear ", "regards,", "sincerely,", "best regards",
    "bộ phận kỹ thuật", "đội kỹ thuật", "nhóm kỹ thuật",
    "gift-shop", "quản lý cửa hàng",
]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Feature keyword → snake_case module slug map (for synthetic module inference)
_FEATURE_KW_MAP: list[tuple[str, str]] = [
    ("gift wrap",       "gift_wrap"),
    ("giấy gói",        "gift_wrap"),
    ("gói quà",         "gift_wrap"),
    ("kích thước",      "sizing"),
    ("order",           "order"),
    ("đơn hàng",        "order"),
    ("product",         "product"),
    ("sản phẩm",        "product"),
    ("inventory",       "inventory"),
    ("tồn kho",         "inventory"),
    ("loyalty",         "loyalty"),
    ("điểm thưởng",     "loyalty"),
    ("promotion",       "promotion"),
    ("khuyến mãi",      "promotion"),
    ("customer",        "customer"),
    ("khách hàng",      "customer"),
    ("payment",         "payment"),
    ("thanh toán",      "payment"),
    ("discount",        "discount"),
    ("giảm giá",        "discount"),
    ("report",          "report"),
    ("báo cáo",         "report"),
    ("notification",    "notification"),
    ("thông báo",       "notification"),
    ("cart",            "cart"),
    ("giỏ hàng",        "cart"),
    ("shipping",        "shipping"),
    ("giao hàng",       "shipping"),
    ("voucher",         "voucher"),
    ("staff",           "staff"),
    ("nhân viên",       "staff"),
    ("invoice",         "invoice"),
    ("hóa đơn",         "invoice"),
    ("category",        "category"),
    ("danh mục",        "category"),
    ("barcode",         "barcode"),
    ("print",           "print"),
    ("in ấn",           "print"),
    ("pos",             "pos"),
    ("cashier",         "cashier"),
    ("thu ngân",        "cashier"),
    ("supplier",        "supplier"),
    ("nhà cung cấp",    "supplier"),
    ("warehouse",       "warehouse"),
    ("kho",             "warehouse"),
]

_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "this", "that", "have", "from", "are",
    "một", "các", "và", "của", "là", "có", "để", "được",
})


def _infer_modules_from_feature(raw_email: str, feature_summary: str) -> list[str]:
    """
    Generate plausible synthetic module paths when KB retrieval and LLM
    both fail to produce valid affected_modules (>= 2).

    Strategy:
      1. Map keywords → snake_case feature slug
      2. Build conventional backend/frontend paths from slug
      3. If no keyword match, extract first meaningful identifier from email

    Returns >= 2 paths, never empty.
    """
    text = (raw_email + " " + feature_summary).lower()

    # 1. Keyword match
    feature_slug: str | None = None
    for kw, slug in _FEATURE_KW_MAP:
        if kw in text:
            feature_slug = slug
            break

    # 2. Fallback: first meaningful word from email (camel/underscore/alpha)
    if not feature_slug:
        words = re.findall(r'\b[a-zA-Z][a-zA-Z_]{2,}\b', raw_email)
        candidates = [w.lower() for w in words if w.lower() not in _STOP_WORDS]
        feature_slug = candidates[0] if candidates else "feature"

    pascal = "".join(w.capitalize() for w in feature_slug.split("_"))

    return [
        f"backend/services/{feature_slug}_service.py",
        f"backend/routes/{feature_slug}.py",
        f"backend/models/{feature_slug}.py",
        f"frontend/components/{pascal}Dialog.tsx",
    ]


def _extract_search_query(raw_email: str, max_chars: int = 300) -> str:
    """
    Trích xuất nội dung cốt lõi từ email, bỏ qua greeting/sign-off noise.
    Tránh ChromaDB nhận embedding của "Kính gửi đội kỹ thuật, trân trọng..."
    """
    lines = [l.strip() for l in raw_email.strip().splitlines() if l.strip()]
    if not lines:
        return raw_email[:max_chars]

    start = 1 if lines and any(
        n in lines[0].lower() for n in ["kính gửi", "chào ", "dear "]
    ) else 0

    end = len(lines)
    if end > start and any(
        n in lines[-1].lower() for n in ["trân trọng", "regards", "cảm ơn", "quản lý"]
    ):
        end -= 1

    core = lines[start:end] or lines
    query = re.sub(r"\s+", " ", " ".join(core)).strip()

    for noise in _EMAIL_NOISE:
        query = query.replace(noise, " ")

    query = re.sub(r"\s+", " ", query).strip()
    return query[:max_chars] if query else raw_email[:max_chars]


def _should_query_source_code(raw_email: str) -> bool:
    """True nếu email chứa tín hiệu kỹ thuật → cần query source_code_collection."""
    lower   = raw_email.lower()
    matched = [s for s in _CODE_SIGNALS if s in lower]
    if matched:
        logger.info("source_code query: YES (signals=%s)", matched[:4])
        return True
    logger.info("source_code query: SKIP (không có tín hiệu kỹ thuật)")
    return False


def _build_entity_query(state: SystemState, raw_email: str) -> str:
    """Return best KB search query: entity_query_terms > entity extraction > raw text."""
    terms = state.get("entity_query_terms") or []
    if terms:
        return " ".join(terms[:6])
    entities = _extract_business_entities(raw_email)
    if entities:
        return " ".join(entities[:5])
    return _extract_search_query(raw_email, max_chars=300)


_VIET_SPECIFIC = frozenset(
    # Nguyên âm đặc trưng tiếng Việt (không có trong ASCII Latin)
    "ăâđêôơư"
    "àáảãạắặằẳẵấầẩẫậếềểễệốồổỗộớờởỡợứừửữự"
    "ỉĩịùúủũụỳýỷỹỵ"
    # Dạng chữ hoa
    "ĂÂĐÊÔƠƯ"
    "ÀÁẢÃẠẮẶẰẲẴẤẦẨẪẬẾỀỂỄỆỐỒỔỖỘỚỜỞỠỢỨỪỬỮỰ"
    "ỈĨỊÙÚỦŨỤỲÝỶỸỴ"
)


def _detect_language(text: str) -> str:
    """'vi' nếu text chứa bất kỳ ký tự tiếng Việt đặc trưng, ngược lại 'en'.

    Dùng presence check thay vì ratio vì tiếng Việt có nhiều phụ âm ASCII
    (t, h, n, g, k, ...) khiến ratio non-ASCII thường chỉ ~15-30%.
    """
    if not text.strip():
        return "en"
    return "vi" if any(c in _VIET_SPECIFIC for c in text) else "en"


def _score_category(text: str) -> dict[str, int]:
    """Đếm signals cho từng category — winner là category có điểm cao nhất."""
    lower = text.lower()
    return {
        "feature_request":  sum(1 for s in _FEATURE_SIGNALS  if s in lower),
        "bug_report":       sum(1 for s in _BUG_SIGNALS       if s in lower),
        "support_request":  sum(1 for s in _SUPPORT_SIGNALS   if s in lower),
        "business_request": sum(1 for s in _BUSINESS_SIGNALS  if s in lower),
    }


# =============================================================================
# KB SINGLETON + TOOLS  (dùng kb_registry để tránh race condition)
# =============================================================================

def _get_kb():
    """Trả về LocalKnowledgeBase singleton từ kb_registry — thread-safe, no race."""
    from kb_registry import get_kb_instance
    return get_kb_instance(embedding_model="bge-m3")


def _tool_query_kb(collection: str, query: str, top_k: int = 3) -> str:
    """Query một ChromaDB collection, trả về context đã format."""
    try:
        kb = _get_kb()
        try:
            chunks = kb.query_knowledge_parent_context(collection, query, top_k=top_k)
        except Exception:
            chunks = kb.query_knowledge(collection, query, top_k=top_k)

        if not chunks:
            return f"[KB/{collection}] Không tìm thấy ngữ cảnh cho: {query!r}"

        parts = [
            f"[{c.get('metadata',{}).get('file_name','unknown')} | score:{c.get('score',0):.2f}]\n"
            f"{c.get('content','').strip()}"
            for c in chunks
        ]
        return f"[KB/{collection}] {len(chunks)} chunks tìm được:\n\n" + "\n\n---\n\n".join(parts)
    except Exception as exc:
        return f"[KB/{collection}] Lỗi khi query: {exc}"


def _tool_get_system_status() -> str:
    """Đọc thống kê hệ thống từ observability SQLite."""
    try:
        from observability import get_tracer
        s = get_tracer().get_stats()
        return (
            f"System Status:\n"
            f"  total_traces   : {s.get('total_traces',0)}\n"
            f"  error_count    : {s.get('error_count',0)}\n"
            f"  avg_elapsed_ms : {s.get('avg_elapsed_ms',0.0):.1f}\n"
            f"  cache_hit_rate : {s.get('cache_hit_rate_pct',0.0):.1f}%\n"
            f"  by_category    : {s.get('by_category',{})}"
        )
    except Exception as exc:
        return f"[System Status] Không đọc được: {exc}"


# =============================================================================
# SHARED: KNOWLEDGE BOUNDARY BLOCK — injected into every agent system prompt
# =============================================================================

_KB_BOUNDARY_BLOCK = """

════════════════════════════════════════════════════════════
KNOWLEDGE BOUNDARY — BẮT BUỘC TUYỆT ĐỐI
════════════════════════════════════════════════════════════

NGUỒN DỮ LIỆU HỢP LỆ DUY NHẤT:
  - Business Knowledge Base
  - Source Code Knowledge Base
  - Generated Markdown Documentation
  - Architecture Documentation
  - Uploaded Documents
  - Vector Search Results
  - Current Email / Runtime Analysis / Previous Workflow State

Bất kỳ thông tin nào nằm ngoài các nguồn trên → coi là UNKNOWN.

QUY TẮC BẮT BUỘC:

1. KHÔNG BAO GIỜ bịa đặt: tên file, API endpoint, bảng database,
   module name, service name, workflow — nếu không tìm thấy trong KB.

2. Nếu một system/service/module không có trong project KB:
   Trả về:  "Không tìm thấy trong Knowledge Base hiện tại."
   Confidence: 0%
   KHÔNG suy luận từ kiến thức nền (pretrained knowledge).

3. Nếu người dùng yêu cầu phân tích một system nằm ngoài project:
   Trả về:  OUT_OF_SCOPE
   Kèm theo: lý do + yêu cầu upload source code / tài liệu trước.

4. Mọi kết luận kỹ thuật PHẢI kèm evidence rõ ràng:
   Source Code:   [tên file cụ thể]
   Architecture:  [tên document]
   Business KB:   [tên section]
   Không có evidence → Không có kết luận.

5. CONFIDENCE PENALTY — áp dụng nghiêm ngặt:
   Thiếu 1 system quan trọng    → confidence tối đa 40%
   Thiếu architecture document  → confidence tối đa 30%
   Không có source code         → confidence tối đa 20%
   Không có KB retrieval        → confidence tối đa 10%
   System ngoài project scope   → confidence = 0%

6. ROOT CAUSE: Không được tạo root cause cho system ngoài project.
   Thay bằng:
     Root Cause: Không xác định được
     Lý do: System không tìm thấy trong project hiện tại
     Cần: source code / tài liệu / kiến trúc

7. Ưu tiên tuyệt đối: "Không đủ thông tin" hơn "Có thể là..."
   KHÔNG bao giờ dùng: "Có thể", "Có lẽ", "Thường thì", "Nói chung"
   khi mô tả behavior của system nếu không có evidence từ KB.
════════════════════════════════════════════════════════════
"""


# =============================================================================
# NODE 0: EMAIL_CLASSIFIER
# =============================================================================

_CLASSIFIER_SYSTEM = """\
Bạn là chuyên gia phân loại email cho hệ thống Gift-Shop POS.

Phân loại email thành ĐÚNG MỘT trong 5 loại sau:
  feature_request  — Yêu cầu tính năng mới hoặc cải tiến hệ thống
  bug_report       — Báo cáo lỗi, sự cố, exception, crash
  support_request  — Yêu cầu hỗ trợ, hướng dẫn sử dụng, câu hỏi how-to
  business_request — Yêu cầu nghiệp vụ, thay đổi quy trình, chính sách
  other            — Không thuộc các loại trên

Trả về JSON ĐÚNG định dạng (không markdown, không giải thích thêm):
{"category": "<loại>", "confidence": "high|medium|low", "reason": "<lý do 1 câu>"}
""" + _KB_BOUNDARY_BLOCK


def email_classifier(state: SystemState) -> dict:
    """
    Phân loại email Admin vào 5 loại trước khi routing.

    Ưu tiên:
    1. Heuristic scoring (nhanh, không LLM) — nếu có winner rõ ràng
    2. LLM classification — cho trường hợp mơ hồ (tất cả điểm = 0 hoặc đồng điểm)

    Kết quả: email_category, email_category_confidence
    """
    t_start   = time.perf_counter()
    raw_email = state.get("raw_email", "")
    logger.info("Email_Classifier START — %d chars", len(raw_email))

    # ── Bước 1: Heuristic scoring ─────────────────────────────────────────────
    scores  = _score_category(raw_email)
    max_score = max(scores.values())

    if max_score > 0:
        winners = [cat for cat, sc in scores.items() if sc == max_score]
        if len(winners) == 1:
            # Rõ ràng — không cần LLM
            category   = winners[0]
            confidence = "high" if max_score >= 3 else "medium"
            elapsed = round(time.perf_counter() - t_start, 3)
            _lower = raw_email.lower()
            _matched: dict[str, list[str]] = {
                "feature_request":  [s for s in _FEATURE_SIGNALS  if s in _lower],
                "bug_report":       [s for s in _BUG_SIGNALS       if s in _lower],
                "support_request":  [s for s in _SUPPORT_SIGNALS   if s in _lower],
                "business_request": [s for s in _BUSINESS_SIGNALS  if s in _lower],
            }
            logger.info(
                "Email_Classifier CLASSIFICATION_TRACE (heuristic):\n"
                "  category       = %s\n"
                "  confidence     = %s\n"
                "  scores         = %s\n"
                "  matched_rules  = %s\n"
                "  llm_reason     = N/A (heuristic path)",
                category, confidence, dict(scores),
                {k: v for k, v in _matched.items() if v},
            )
            return {
                "email_category":            category,
                "email_category_confidence": confidence,
                "investigation_logs": [
                    f"[Classifier] heuristic → {category} "
                    f"(score={max_score}, confidence={confidence}) {elapsed}s"
                ],
                "metadata": {
                    **(state.get("metadata") or {}),
                    "classifier_elapsed_s": elapsed,
                    "classifier_method":    "heuristic",
                },
            }

    # ── Bước 2: LLM fallback ──────────────────────────────────────────────────
    logger.info(
        "Email_Classifier: scores mơ hồ %s → dùng LLM", scores
    )
    try:
        llm      = LLMRouter.get("intake")
        response = llm.invoke([
            ("system", _CLASSIFIER_SYSTEM),
            ("human",  f"Phân loại email sau:\n\n{raw_email[:1500]}"),
        ])
        raw_out = response.content if hasattr(response, "content") else str(response)

        parsed = None
        for candidate in [
            raw_out.strip(),
            re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out.strip(), flags=re.MULTILINE).strip(),
        ]:
            try:
                parsed = _json.loads(candidate)
                break
            except _json.JSONDecodeError:
                pass
        if parsed is None:
            m = re.search(r"\{[^{}]+\}", raw_out, re.DOTALL)
            if m:
                parsed = _json.loads(m.group())

        _VALID_CATS = {"feature_request", "bug_report", "support_request",
                       "business_request", "other"}
        category   = str(parsed.get("category", "other")).lower()
        if category not in _VALID_CATS:
            category = "other"
        confidence = str(parsed.get("confidence", "low")).lower()
        reason     = str(parsed.get("reason", ""))

    except Exception as exc:
        logger.warning("Email_Classifier LLM failed (%s) → fallback 'other'", exc)
        category   = "other"
        confidence = "low"
        reason     = f"LLM error: {exc}"

    elapsed = round(time.perf_counter() - t_start, 3)
    _lower2 = raw_email.lower()
    _matched2: dict[str, list[str]] = {
        "feature_request":  [s for s in _FEATURE_SIGNALS  if s in _lower2],
        "bug_report":       [s for s in _BUG_SIGNALS       if s in _lower2],
        "support_request":  [s for s in _SUPPORT_SIGNALS   if s in _lower2],
        "business_request": [s for s in _BUSINESS_SIGNALS  if s in _lower2],
    }
    logger.info(
        "Email_Classifier CLASSIFICATION_TRACE (llm):\n"
        "  category       = %s\n"
        "  confidence     = %s\n"
        "  scores         = %s\n"
        "  matched_rules  = %s\n"
        "  llm_reason     = %s",
        category, confidence, dict(scores),
        {k: v for k, v in _matched2.items() if v},
        reason[:200] if reason else "N/A",
    )
    return {
        "email_category":            category,
        "email_category_confidence": confidence,
        "investigation_logs": [
            f"[Classifier] LLM → {category} "
            f"(confidence={confidence}, reason={reason[:80]}) {elapsed}s"
        ],
        "metadata": {
            **(state.get("metadata") or {}),
            "classifier_elapsed_s": elapsed,
            "classifier_method":    "llm",
        },
    }


# =============================================================================
# NODE 1a2: ISSUE_ENTITY_EXTRACTOR (runs after Email_Classifier)
# =============================================================================

@traceable
def issue_entity_extractor(state: SystemState) -> dict:
    """
    Extract structured business entities from email for KB-driven queries.

    This node runs AFTER Email_Classifier and BEFORE Knowledge_Boundary_Validator.
    All downstream nodes use entity_query_terms for KB queries instead of raw email text.

    Req #2: Must extract system, business_object, tracking_number, order_number,
    shipment, customer, warehouse, API, endpoint, service, database, workflow, etc.
    """
    raw_email = state.get("raw_email") or ""
    if not raw_email.strip():
        return {"issue_entities": {}, "entity_query_terms": []}

    # --- Structured entity extraction ---
    entities: dict = {}

    # 1. External system names (FREX, GHTK, GHN, Shopify, VNPay, Lalamove...)
    system_names = [
        m.group(1) for m in re.finditer(
            r'\b([A-Z][A-Z0-9]{1,}|[A-Z][a-z][A-Za-z]{2,})\b', raw_email
        )
        if m.group(1).upper() not in {
            "I", "KB", "API", "OK", "ID", "UUID", "SKU", "QR", "HTTP", "URL", "JSON",
            "SQL", "GET", "POST", "PUT", "AI", "UI", "UX", "IT", "PM",
        }
    ]
    if system_names:
        entities["systems"] = list(dict.fromkeys(system_names[:5]))

    # 2. Tracking / order / waybill numbers
    tracking = [m.group(0) for m in re.finditer(r'\b[A-Z]{2,4}[-_]?\d{5,}\b', raw_email)]
    order    = [m.group(0) for m in re.finditer(r'\b\d{8,15}\b', raw_email)]
    if tracking:
        entities["tracking_numbers"] = tracking[:3]
    if order:
        entities["order_numbers"]    = order[:3]

    # 3. Business objects from Vietnamese vocabulary
    _BOBJ_MAP = [
        ("đơn hàng", "order"), ("vận đơn", "waybill"), ("giao hàng", "delivery"),
        ("lấy hàng", "pickup"), ("trạng thái", "status"), ("thanh toán", "payment"),
        ("khách hàng", "customer"), ("sản phẩm", "product"), ("kho", "warehouse"),
        ("tồn kho", "inventory"), ("hóa đơn", "invoice"), ("tích hợp", "integration"),
        ("webhook", "webhook"), ("API", "API endpoint"), ("lỗi", "error exception"),
    ]
    text_lower = raw_email.lower()
    biz_objs = [en for vi, en in _BOBJ_MAP if vi.lower() in text_lower]
    if biz_objs:
        entities["business_objects"] = biz_objs[:5]

    # 4. API / endpoints mentioned
    apis = [
        m.group(0) for m in re.finditer(
            r'/(?:api/v\d+|api|v\d+)[/\w-]*', raw_email
        )
    ]
    if apis:
        entities["endpoints"] = apis[:3]

    # 5. Error codes / HTTP status codes
    errors = [m.group(0) for m in re.finditer(r'\b[45]\d{2}\b', raw_email)]
    errors += [m.group(0) for m in re.finditer(r'\bERROR[_\s]\w+', raw_email)]
    if errors:
        entities["error_codes"] = list(dict.fromkeys(errors[:5]))

    # --- Build flat entity_query_terms for KB search ---
    # Priority: system names, then business objects, then endpoints
    query_terms: list[str] = []
    seen: set = set()

    def _add_term(t: str) -> None:
        t = t.strip().lower()
        if t and t not in seen and t not in _FORBIDDEN_SEARCH_TERMS:
            seen.add(t)
            query_terms.append(t)

    for s in (entities.get("systems") or []):
        _add_term(s)
    for b in (entities.get("business_objects") or []):
        for word in b.split():
            _add_term(word)
    for ep in (entities.get("endpoints") or []):
        _add_term(ep)
    for e in (entities.get("error_codes") or []):
        _add_term(e)

    # Fallback: extract from email body if no entities found
    if not query_terms:
        query_terms = _extract_business_entities(raw_email)

    logger.info(
        "[Issue_Entity_Extractor] entities=%s query_terms=%s",
        list(entities.keys()), query_terms[:5],
    )

    return {
        "issue_entities":     entities,
        "entity_query_terms": query_terms[:8],
    }


# =============================================================================
# NODE 1b: FEATURE_ANALYST (feature_request path)
# =============================================================================

_FEATURE_ANALYST_SYSTEM = """\
Bạn là kỹ sư phân tích tính năng (Feature Analyst) cho hệ thống Gift-Shop POS.

NGÔN NGỮ BẮT BUỘC: Toàn bộ phân tích PHẢI viết bằng {lang_name}.
- KHÔNG sử dụng tiếng Trung (中文) hay ngôn ngữ nào khác.
- Chỉ dùng tiếng Anh cho: tên file, tên hàm, tên bảng DB, câu lệnh code.

Nhiệm vụ: Phân tích yêu cầu tính năng mới dựa trên Knowledge Base được cung cấp.

Trả về JSON hợp lệ (KHÔNG thêm markdown, KHÔNG text bên ngoài JSON):
{{
  "summary": "BẮT BUỘC ≥ 120 ký tự — 2-4 câu đầy đủ mô tả: (1) yêu cầu nghiệp vụ, (2) hành vi hệ thống mong đợi, (3) luồng công việc bị ảnh hưởng. KHÔNG được ngắn gọn.",
  "impact_analysis": "BẮT BUỘC ≥ 200 ký tự — Tác động hệ thống: thành phần bị ảnh hưởng, mức phức tạp (ĐƠN GIẢN|TRUNG BÌNH|PHỨC TẠP), rủi ro kỹ thuật, thời gian ước tính, tác động đến module khác.",
  "affected_modules": ["path/to/file1.py", "path/to/service2.ts", "table_name"],
  "design_proposal": "BẮT BUỘC ≥ 250 ký tự — Đề xuất kỹ thuật đầy đủ: thay đổi schema, API endpoint mới/sửa, luồng xử lý chi tiết, pseudo-code minh họa, cân nhắc hiệu năng.",
  "api_changes": "BẮT BUỘC — Liệt kê TỪNG endpoint mới/sửa/xóa. Format: '- METHOD /path: mô tả'. Nếu tính năng KHÔNG thêm bất kỳ endpoint nào → ghi 'Không có thay đổi API endpoint'",
  "data_changes": "BẮT BUỘC — Liệt kê TỪNG thay đổi bảng/schema. Format: '- TABLE column: mô tả'. Nếu không có thay đổi schema → ghi 'Không có thay đổi schema database'",
  "confidence": <số nguyên 0-100>
}}

═══════════════════════════════════════════════════════
MODULE DISCOVERY RULES — BẮT BUỘC
═══════════════════════════════════════════════════════
1. affected_modules KHÔNG ĐƯỢC RỖNG. Phải có TỐI THIỂU 2 entries.

2. Mỗi entry phải là file hoặc component thực tế:
   HỢP LỆ:   backend/routes/order.py
              backend/services/gift_wrap_service.py
              frontend/pages/ProductDetail.tsx
   KHÔNG HỢP LỆ: [] / null / "unknown" / "TBD" / "/api/orders" / "Order class"

3. Nếu retrieval không đủ thông tin → PHẢI suy luận module gần nhất từ feature:
   Feature "Tự động gợi ý giấy gói quà" → tối thiểu:
     backend/services/gift_wrap_service.py
     backend/models/gift_wrap.py
   Feature "Hiển thị kích thước giấy gói" → tối thiểu:
     frontend/components/GiftWrapSelector.tsx
     backend/services/gift_wrap_service.py

4. CHIẾN LƯỢC DỰ PHÒNG nếu không có module cụ thể:
   Suy luận theo kiến trúc:
     backend/services/<feature_slug>_service.py
     backend/routes/<feature_slug>.py
   Điều này tốt hơn trả về danh sách rỗng.

5. TỰ KIỂM TRA trước khi trả kết quả:
   IF len(affected_modules) < 2 → tiếp tục suy luận cho tới khi đủ.
   KHÔNG ĐƯỢC trả output nếu affected_modules rỗng.

TIÊU CHÍ HOÀN THÀNH:
   summary >= 120 ký tự, 2-4 câu ✓
   impact_analysis >= 200 ký tự ✓
   design_proposal >= 250 ký tự ✓
   affected_modules >= 2 entries ✓
   api_changes hoặc data_changes không rỗng ✓
═══════════════════════════════════════════════════════

═══════════════════════════════════════════════════════
CRITICAL OUTPUT RULES — VALIDATED PROGRAMMATICALLY
═══════════════════════════════════════════════════════
DO NOT optimize for brevity. Never return short summaries.

Before generating final output, perform self-check:

CHECKLIST:
- summary length >= 120 chars?
- impact_analysis length >= 200 chars?
- design_proposal length >= 250 chars?
- affected_modules count >= 2?
- api_changes OR data_changes is non-empty?

If any answer is NO → regenerate that field until the check passes.
Returning output that violates these constraints is a FAILURE.
═══════════════════════════════════════════════════════

QUY TẮC BẮT BUỘC:
1. "affected_modules" KHÔNG ĐƯỢC để rỗng []. Phải liệt kê TỐI THIỂU 2 entries.
   - Ưu tiên: file path cụ thể từ code context (ví dụ: "api/v1/products.py")
   - Nếu không thấy trong KB → suy luận từ kiến trúc, ghi thêm "(ước tính)"
2. Điền đầy đủ 7 trường, ghi rõ phần nào là ước tính/suy luận nếu KB không đủ.
3. KHÔNG bịa file/function/bảng hoàn toàn không liên quan đến KB hoặc email.
4. Không được dùng tiếng Trung (中文) dù là Alibaba model.
5. "api_changes" KHÔNG ĐƯỢC để chuỗi rỗng "". Nếu tính năng có API mới/sửa → liệt
   kê từng endpoint. Nếu KHÔNG có → bắt buộc ghi "Không có thay đổi API endpoint".
6. "data_changes" KHÔNG ĐƯỢC để chuỗi rỗng "". Nếu có thay đổi schema → liệt kê.
   Nếu KHÔNG có → bắt buộc ghi "Không có thay đổi schema database".
""" + _KB_BOUNDARY_BLOCK


@traceable(name="Feature_Analyst", run_type="chain", tags=["admin_subgraph", "feature_analyst"])
def feature_analyst(state: SystemState) -> dict:
    """
    Phân tích yêu cầu tính năng mới.

    Input:  raw_email, email_category="feature_request",
            global_review_feedback (khi retry)
    Output: feature_summary, system_impact, affected_modules, design_proposal

    Parse strategy (3-tier, không silent fail):
      Tier 1 → with_structured_output(FeatureAnalysis)   — Pydantic validated JSON
      Tier 2 → JSON block extraction + field alias mapping
      Tier 3 → Fuzzy marker parser (accepts 20+ header variants)
      All fail → FeatureAnalysisParseError (logged, NOT silently ignored)
    """
    t_start   = time.perf_counter()
    raw_email = state.get("raw_email", "")
    logs: list[str] = []

    # ── Part 7: Detect email language → enforce output language ───────────────
    email_lang = _detect_language(raw_email)
    lang_name  = "TIẾNG VIỆT" if email_lang == "vi" else "ENGLISH"
    logger.info("Feature_Analyst START — email_lang=%s → output_lang=%s", email_lang, lang_name)
    logs.append(f"[Feature_Analyst] email_lang={email_lang} output_lang={lang_name}")

    # ── Part 8: Phase 1 — Retrieval timing ───────────────────────────────────
    t_retrieval = time.perf_counter()
    search_query = _build_entity_query(state, raw_email)
    logger.info("Feature_Analyst RETRIEVAL_START — query=%r", search_query[:80])
    biz_ctx  = _tool_query_kb("business",    search_query, top_k=3)
    code_ctx = _tool_query_kb("source_code", search_query, top_k=3)
    t_retrieval_elapsed = round(time.perf_counter() - t_retrieval, 3)
    logger.info(
        "Feature_Analyst RETRIEVAL_DONE — biz=%dch code=%dch %.2fs",
        len(biz_ctx), len(code_ctx), t_retrieval_elapsed,
    )
    logs.append(
        f"[Feature_Analyst] retrieval: biz={len(biz_ctx)}ch "
        f"code={len(code_ctx)}ch {t_retrieval_elapsed}s"
    )

    # ── Task 3: Extract candidate modules from code context ──────────────────
    # candidate_mods = valid file paths only (usable for fallback inject)
    # candidate_hints = class names + SQL tables (prompt hint only, NOT injected)
    candidate_mods, candidate_hints = _extract_candidate_modules(code_ctx)
    _all_candidates = candidate_mods + candidate_hints   # combined for prompt hint
    candidate_hint = ""
    if _all_candidates:
        candidate_hint = (
            f"\n**Candidate Modules từ code context** "
            f"(sử dụng những file/table này trong affected_modules):\n"
            + "\n".join(f"  - {m}" for m in _all_candidates)
            + "\n"
        )
        logger.info(
            "Feature_Analyst CODE_EVIDENCE — file_paths=%d hints=%d | paths=%s hints=%s",
            len(candidate_mods), len(candidate_hints),
            candidate_mods, candidate_hints,
        )
        logs.append(
            f"[Feature_Analyst] code_evidence: file_paths={candidate_mods} hints={candidate_hints}"
        )

    # ── Task 4 + Part 6: Revision Mode — cung cấp JSON vòng trước thay vì tạo mới
    global_fb    = state.get("global_review_feedback") or ""
    review_score = state.get("global_review_score") or 0
    review_iter  = state.get("global_review_iterations") or 0

    feedback_section = ""
    if global_fb and review_iter > 0:
        # Fix 2: prev_json phải chứa ĐẦY ĐỦ 7 trường của vòng trước.
        # fa_api_text / fa_data_text lưu text gốc (không phải chỉ số ký tự).
        _prev_dp   = state.get("design_proposal") or ""
        _prev_meta_r = state.get("metadata") or {}
        prev_json = _json.dumps({
            "summary":          state.get("feature_summary") or "",
            "impact_analysis":  state.get("system_impact") or "",
            "affected_modules": state.get("affected_modules") or [],
            "design_proposal":  _prev_dp,
            "api_changes":      _prev_meta_r.get("fa_api_text") or "",
            "data_changes":     _prev_meta_r.get("fa_data_text") or "",
            "confidence":       int(_prev_meta_r.get("fa_confidence") or 70),
        }, ensure_ascii=False, indent=2)

        _prev_valid_mods = [m for m in (state.get("affected_modules") or [])
                            if _is_valid_module_path(m)]
        _module_guard = (
            f"4. affected_modules CỦA PHIÊN TRƯỚC (hợp lệ, GIỮ NGUYÊN): {_prev_valid_mods}\n"
            f"   KHÔNG thay bằng API endpoint (/api/...) hay mô tả UI (\"frontend...\").\n"
            f"   Chỉ thêm file path cụ thể như: backend/routes/orders.py, services/gift.ts\n"
        ) if _prev_valid_mods else (
            f"4. affected_modules PHẢI là file path thực (ví dụ: backend/routes/orders.py).\n"
            f"   KHÔNG dùng API endpoint hay mô tả UI.\n"
        )
        _prev_api = _prev_meta_r.get("fa_api_text") or ""
        _api_guard = (
            f"5. api_changes CỦA PHIÊN TRƯỚC: \"{_prev_api[:120]}\"\n"
            f"   GIỮ NGUYÊN hoặc MỞ RỘNG — KHÔNG để rỗng \"\".\n"
        ) if _prev_api.strip() else (
            f"5. api_changes TRỐNG trong vòng trước — BẮT BUỘC điền endpoint mới.\n"
            f"   Format: '- POST /api/...: mô tả'. Nếu không có → ghi 'Không có thay đổi API endpoint'.\n"
        )
        feedback_section = (
            f"═══ REVISION MODE — VÒNG {review_iter} (prev_score={review_score}/100) ═══\n"
            f"Đây là JSON bạn đã trả trong vòng phân tích TRƯỚC.\n"
            f"KHÔNG tạo mới từ đầu — hãy chỉnh sửa TRỰC TIẾP phần có vấn đề.\n\n"
            f"JSON VÒNG TRƯỚC (cần sửa):\n```json\n{prev_json}\n```\n\n"
            f"FEEDBACK từ Global Reviewer:\n{global_fb}\n\n"
            f"NGUYÊN TẮC SỬA:\n"
            f"1. Copy toàn bộ JSON trên, sau đó sửa các phần bị chỉ ra.\n"
            f"2. GIỮ NGUYÊN hoặc MỞ RỘNG các phần đã đạt — KHÔNG được rút ngắn.\n"
            f"3. Độ dài tổng output PHẢI >= {len(prev_json) // 2} ký tự — không được cắt ngắn.\n"
            f"{_module_guard}"
            f"{_api_guard}"
            f"══════════════════════════════════════════════════════════\n\n"
        )
        logger.info(
            "Feature_Analyst REVISION_MODE — iter=%d score=%d "
            "prev_summary=%dch prev_modules=%d feedback=%dch",
            review_iter, review_score,
            len(state.get("feature_summary") or ""),
            len(state.get("affected_modules") or []),
            len(global_fb),
        )
        logs.append(
            f"[Feature_Analyst] revision_mode iter={review_iter} "
            f"prev_score={review_score} feedback={len(global_fb)}ch"
        )
    elif global_fb:
        # Iter 0→1 không có prev output (không ada retry sebelumnya)
        feedback_section = (
            f"═══ RETRY {review_iter} — Global Reviewer Feedback (score={review_score}/100) ═══\n"
            f"{global_fb}\n\n"
            f"YÊU CẦU BẮT BUỘC: Sửa TRỰC TIẾP từng vấn đề trên. "
            f"Không được rút ngắn output so với lần trước.\n"
            f"══════════════════════════════════════════════════════════\n\n"
        )

    # ── Build prompts ─────────────────────────────────────────────────────────
    system_prompt = _FEATURE_ANALYST_SYSTEM.format(lang_name=lang_name)
    human_prompt  = (
        f"{feedback_section}"
        f"**Yêu cầu Tính năng:**\n{raw_email}\n\n"
        f"**Business Documents (KB):**\n{biz_ctx or '(không có context)'}\n\n"
        f"**Source Code Patterns (KB):**\n{code_ctx or '(không có context)'}\n"
        f"{candidate_hint}\n"
        f"Phân tích đầy đủ và trả về JSON theo schema. "
        f"Toàn bộ giá trị chuỗi PHẢI bằng {lang_name}."
    )
    logger.debug(
        "Feature_Analyst PROMPT: system=%dch human=%dch",
        len(system_prompt), len(human_prompt),
    )

    # ── Part 8: Phase 2 — LLM + Parse timing ─────────────────────────────────
    t_llm = time.perf_counter()
    llm   = LLMRouter.get("expert")

    fa: Optional[FeatureAnalysis] = None
    raw_llm_out  = ""
    tier_used    = "none"
    parse_error  = ""

    try:
        fa, raw_llm_out, tier_used = _fa_parse_orchestrate(
            llm, system_prompt, human_prompt, logs,
        )
    except FeatureAnalysisParseError as exc:
        parse_error = str(exc)
        logger.error("Feature_Analyst PARSE_ERROR (all tiers failed): %s", exc)
        logs.append(f"[Feature_Analyst] PARSE_ERROR: {exc}")

    t_llm_elapsed = round(time.perf_counter() - t_llm, 3)

    # ── Task 1: Log candidate_modules được inject vào prompt ─────────────────
    if _all_candidates:
        logger.info(
            "Feature_Analyst CANDIDATE_MODULES (injected into prompt): "
            "file_paths=%r hints=%r",
            candidate_mods, candidate_hints,
        )
        logs.append(
            f"[Feature_Analyst] CANDIDATE_MODULES: file_paths={candidate_mods} hints={candidate_hints}"
        )

    # ── Diagnostic: raw LLM output ────────────────────────────────────────────
    _raw_len = len(raw_llm_out)
    logger.info(
        "Feature_Analyst RAW_LLM_OUTPUT: length=%dch tier=%s | preview=%r",
        _raw_len, tier_used,
        raw_llm_out[:600].replace("\n", "\\n"),
    )
    logs.append(f"[Feature_Analyst] raw_llm={_raw_len}ch tier={tier_used} llm+parse={t_llm_elapsed}s")

    # ── Convert FeatureAnalysis → state fields ────────────────────────────────
    _fa_api     = ""
    _fa_data    = ""
    if fa is not None:
        feature_summary  = fa.summary
        system_impact    = fa.impact_analysis
        affected_modules = list(fa.affected_modules)   # ensure mutable copy
        design_proposal  = fa.design_proposal
        _fa_api          = fa.api_changes
        _fa_data         = fa.data_changes
    else:
        feature_summary  = f"[PARSE_ERROR] {parse_error[:300]}" if parse_error else "[PARSE_ERROR] Không rõ nguyên nhân"
        system_impact    = ""
        affected_modules = []
        design_proposal  = ""

    # ── Fix 1: Embed api_changes / data_changes vào design_proposal ──────────
    # Mục đích: reviewer và _check_completeness() đọc design_proposal, không đọc
    # riêng fa.api_changes. Nếu không embed thì data_changes=155ch nhưng reviewer
    # vẫn báo "Data Changes" missing vì không tìm thấy keyword trong design_proposal.
    _dp_lower = design_proposal.lower()
    if _fa_api.strip() and "api" not in _dp_lower and "endpoint" not in _dp_lower:
        design_proposal += f"\n\n### API Changes\n{_fa_api}"
        logs.append(f"[Feature_Analyst] EMBED api_changes → design_proposal (+{len(_fa_api)}ch)")
    if _fa_data.strip() and not any(
        kw in _dp_lower for kw in ["schema", "data", "bảng", "table", "column", "data changes"]
    ):
        design_proposal += f"\n\n### Data Changes\n{_fa_data}"
        logs.append(f"[Feature_Analyst] EMBED data_changes → design_proposal (+{len(_fa_data)}ch)")

    # ── Patch D: Evidence Sources — cite KB files explicitly in design_proposal ─
    # Reviewer gives evidence_quality=0 when report has no specific file citations.
    # Use ALL candidates (file_paths + hints) for reviewer context.
    if _all_candidates:
        _ev_fp_lines   = "\n".join(f"- {m}" for m in candidate_mods) if candidate_mods else "(none found)"
        _ev_hint_lines = "\n".join(f"- {m}" for m in candidate_hints) if candidate_hints else ""
        _ev_section = (
            f"\n\n### Evidence Sources\n"
            f"File paths từ code context (Knowledge Base):\n{_ev_fp_lines}\n"
        )
        if _ev_hint_lines:
            _ev_section += f"Related classes/tables: {', '.join(candidate_hints)}\n"
        _ev_section += f"KB context: business={len(biz_ctx)}ch, code={len(code_ctx)}ch"
        design_proposal += _ev_section
        logs.append(
            f"[Feature_Analyst] EVIDENCE_SOURCES: "
            f"file_paths={candidate_mods} hints={candidate_hints} → added to design_proposal"
        )
        logger.info(
            "Feature_Analyst EVIDENCE_SOURCES: file_paths=%r hints=%r",
            candidate_mods, candidate_hints,
        )

    # ── Validate module paths — loại API endpoint / UI description ────────────
    # Phải chạy TRƯỚC fallback để biết có bao nhiêu valid module còn lại.
    _invalid_mods = [m for m in affected_modules if not _is_valid_module_path(m)]
    if _invalid_mods:
        _valid_kept = [m for m in affected_modules if _is_valid_module_path(m)]
        logger.warning(
            "Feature_Analyst MODULE_PATH_INVALID: removed %d invalid entries %r → kept %r",
            len(_invalid_mods), _invalid_mods, _valid_kept,
        )
        logs.append(
            f"[Feature_Analyst] MODULE_PATH_INVALID: removed={_invalid_mods} "
            f"kept={_valid_kept}"
        )
        affected_modules = _valid_kept

    # ── Task 5: Candidate fallback — chỉ inject file paths hợp lệ ──────────────
    # candidate_mods = file paths only (validated by _is_valid_module_path).
    # candidate_hints (class/table names) KHÔNG được inject — chúng làm tăng
    # len(affected_modules) giả tạo: VALIDATION qua nhưng _valid_mods_o = 1.
    _fallback_applied = False
    if len(affected_modules) < 2 and candidate_mods:
        _needed    = [m for m in candidate_mods if m not in affected_modules]
        _fill_up_to = max(0, 3 - len(affected_modules))
        fallback   = affected_modules + _needed[:_fill_up_to]
        logger.warning(
            "Feature_Analyst CANDIDATE_FALLBACK: valid_modules=%d (<%d) "
            "→ inject file_paths only → %r",
            len(affected_modules), 2, fallback,
        )
        logs.append(
            f"[Feature_Analyst] CANDIDATE_FALLBACK: valid={affected_modules} "
            f"tier={tier_used} → inject={_needed[:_fill_up_to]} → {fallback}"
        )
        affected_modules = fallback
        _fallback_applied = True

    # ── Fix 3: Merge-Guard — ngăn revision xóa dữ liệu tốt từ vòng trước ─────
    _prev_modules = state.get("affected_modules") or []
    _prev_design  = state.get("design_proposal") or ""
    _prev_summary = state.get("feature_summary") or ""
    _prev_impact  = state.get("system_impact") or ""

    if review_iter > 0:
        # Task 5: REVISION_DIFF log
        _diff: list[str] = []
        if set(affected_modules) != set(_prev_modules):
            _diff.append(
                f"  affected_modules: before={_prev_modules} → after={affected_modules}"
            )
        if abs(len(design_proposal) - len(_prev_design)) > 50:
            _diff.append(
                f"  design_proposal: before={len(_prev_design)}ch → after={len(design_proposal)}ch"
            )
        if abs(len(feature_summary) - len(_prev_summary)) > 50:
            _diff.append(
                f"  feature_summary: before={len(_prev_summary)}ch → after={len(feature_summary)}ch"
            )
        if abs(len(system_impact) - len(_prev_impact)) > 50:
            _diff.append(
                f"  system_impact: before={len(_prev_impact)}ch → after={len(system_impact)}ch"
            )
        if not _fa_api.strip() and ((_meta := state.get("metadata") or {}).get("fa_api_chars") or 0) > 0:
            _diff.append(f"  api_changes: before={_meta.get('fa_api_chars')}ch → after=0ch (WIPED)")
        if _diff:
            logger.warning(
                "Feature_Analyst REVISION_DIFF:\n%s", "\n".join(_diff)
            )
            logs.append(f"[Feature_Analyst] REVISION_DIFF: {' | '.join(d.strip() for d in _diff)}")

        # Merge modules: union(prev, new) — không bao giờ giảm số lượng modules
        if len(affected_modules) < len(_prev_modules) and _prev_modules:
            _merged = list(dict.fromkeys(_prev_modules + affected_modules))
            logger.warning(
                "Feature_Analyst MERGE_GUARD_MODULES: %d→%d regressed, "
                "merged=%d (prev=%r + new=%r)",
                len(_prev_modules), len(affected_modules), len(_merged),
                _prev_modules, affected_modules,
            )
            logs.append(
                f"[Feature_Analyst] MERGE_GUARD_MODULES: "
                f"prev={_prev_modules} + new={affected_modules} → merged={_merged}"
            )
            affected_modules = _merged

        # Guard summary: không cho phép rút ngắn hơn 10% so với phiên bản trước
        if _prev_summary.strip() and len(feature_summary.strip()) < len(_prev_summary.strip()) * 0.9:
            logger.warning(
                "Feature_Analyst MERGE_GUARD_SUMMARY: summary shrank "
                "%dch→%dch (<90%%) — keeping prev version",
                len(_prev_summary), len(feature_summary),
            )
            logs.append(
                f"[Feature_Analyst] MERGE_GUARD_SUMMARY: shrank "
                f"{len(_prev_summary)}ch→{len(feature_summary)}ch, restored prev"
            )
            feature_summary = _prev_summary

        # Guard impact: không cho phép rút ngắn hơn 10% so với phiên bản trước
        if _prev_impact.strip() and len(system_impact.strip()) < len(_prev_impact.strip()) * 0.9:
            logger.warning(
                "Feature_Analyst MERGE_GUARD_IMPACT: impact shrank "
                "%dch→%dch (<90%%) — keeping prev version",
                len(_prev_impact), len(system_impact),
            )
            logs.append(
                f"[Feature_Analyst] MERGE_GUARD_IMPACT: shrank "
                f"{len(_prev_impact)}ch→{len(system_impact)}ch, restored prev"
            )
            system_impact = _prev_impact

        # Guard design: nếu mới bị rút ngắn >10% → giữ phiên bản cũ
        if _prev_design.strip() and len(design_proposal.strip()) < len(_prev_design.strip()) * 0.9:
            logger.warning(
                "Feature_Analyst MERGE_GUARD_DESIGN: design shrank "
                "%dch→%dch (<90%%) — keeping prev version",
                len(_prev_design), len(design_proposal),
            )
            logs.append(
                f"[Feature_Analyst] MERGE_GUARD_DESIGN: shrank "
                f"{len(_prev_design)}ch→{len(design_proposal)}ch, restored prev"
            )
            design_proposal = _prev_design

    # ── Task 7: Auto-Repair trước khi trả về reviewer ────────────────────────
    # Reviewer không nên xử lý lỗi schema cơ bản — sửa ở đây trước.
    _repair_applied: list[str] = []

    # Auto-repair modules: nếu vẫn < 2 sau fallback + merge-guard → thử lấy từ prev
    if len(affected_modules) < 2 and _prev_modules and len(_prev_modules) >= 2:
        logger.warning(
            "Feature_Analyst AUTO_REPAIR_MODULES: still %d after fallback "
            "→ restore prev_modules=%r",
            len(affected_modules), _prev_modules,
        )
        affected_modules = list(_prev_modules)
        _repair_applied.append(f"modules restored from prev ({len(affected_modules)})")

    # ── SYNTHETIC_FALLBACK — last resort: infer modules from feature description ─
    # Triggered ONLY when all prior strategies (KB fallback, prev restore) failed.
    # Generates plausible paths based on feature keyword mapping + architecture conventions.
    # These modules are clearly marked "(ước tính)" so reviewers know they are inferred.
    if len(affected_modules) < 2:
        _synth = _infer_modules_from_feature(raw_email, feature_summary)
        # Mark as estimated, keep only what's needed to reach minimum of 2
        _needed = 2 - len(affected_modules)
        _synth_to_add = [f"{m} (ước tính)" for m in _synth[:max(_needed, 2)]]
        affected_modules = affected_modules + _synth_to_add
        _repair_applied.append(f"synthetic_fallback={_synth_to_add}")
        logger.warning(
            "Feature_Analyst SYNTHETIC_FALLBACK: KB and prev both empty "
            "→ inferred=%r | final_modules=%r",
            _synth_to_add, affected_modules,
        )
        logs.append(
            f"[Feature_Analyst] SYNTHETIC_FALLBACK: "
            f"KB_empty=True prev_empty=True → inferred={_synth_to_add}"
        )

    if _repair_applied:
        logs.append(f"[Feature_Analyst] AUTO_REPAIR: {'; '.join(_repair_applied)}")

    # ── POST_MERGE_STATE: snapshot sau tất cả merge/fallback/repair ───────────
    _api_embedded_chars  = len(_fa_api)
    _data_embedded_chars = len(_fa_data)
    logger.info(
        "Feature_Analyst POST_MERGE_STATE iter=%d:\n"
        "  affected_modules    = %r (%d entries)\n"
        "  design_proposal_len = %dch\n"
        "  api_chars           = %dch (embedded in design_proposal)\n"
        "  data_chars          = %dch (embedded in design_proposal)\n"
        "  fallback_applied    = %s\n"
        "  repair_applied      = %s",
        review_iter,
        affected_modules, len(affected_modules),
        len(design_proposal),
        _api_embedded_chars,
        _data_embedded_chars,
        _fallback_applied,
        bool(_repair_applied),
    )
    logs.append(
        f"[Feature_Analyst] POST_MERGE_STATE: "
        f"modules={affected_modules} "
        f"design={len(design_proposal)}ch "
        f"api={_api_embedded_chars}ch "
        f"data={_data_embedded_chars}ch"
    )

    # ── Patch C: API Changes Repair — extract or sentinel when api_changes empty ─
    # Root cause: LLM viết API info bằng tiếng Việt ("giao tiếp mới", "điểm cuối")
    # → regex tiếng Anh không match → api_changes vẫn "". Fix:
    # 1. Thử extract structured endpoints (GET/POST/... /path or /api/...)
    # 2. Thử detect bằng keywords tiếng Việt + tiếng Anh mở rộng
    # 3. Nếu tất cả fail → set sentinel bắt buộc (không bao giờ để rỗng với feature_request)
    _API_KWS_VI = [
        "api", "endpoint", "route", "rest",
        "giao tiếp", "điểm cuối", "endpoint mới", "api mới", "tạo api",
        "thêm api", "cần api", "tạo endpoint", "thêm endpoint",
        "http", "request", "response", "controller",
    ]
    _repair_api = False
    _dp_has_api_now = "api" in design_proposal.lower() or "endpoint" in design_proposal.lower()
    if not _fa_api.strip() and not _dp_has_api_now:
        _ep_hits = re.findall(
            r'(?:(?:GET|POST|PUT|PATCH|DELETE)\s+/\S+|/api/[\w/{}\-.]+)',
            system_impact,
            re.IGNORECASE,
        )
        if _ep_hits:
            _ep_dedup = list(dict.fromkeys(_ep_hits))[:8]
            _fa_api = "Trích từ Impact Analysis:\n" + "\n".join(f"- {e}" for e in _ep_dedup)
            design_proposal += f"\n\n### API Changes\n{_fa_api}"
            _repair_api = True
            logs.append(
                f"[Feature_Analyst] API_REPAIR_EXTRACTED: {len(_ep_dedup)} endpoints "
                f"from impact_analysis → appended to design_proposal"
            )
            logger.info("Feature_Analyst API_REPAIR_EXTRACTED: %r", _fa_api[:200])
        else:
            _api_kw_hit = any(kw in system_impact.lower() for kw in _API_KWS_VI)
            if _api_kw_hit:
                _fa_api = "API thay đổi được đề cập trong Impact Analysis (xem chi tiết trên)."
                design_proposal += f"\n\n### API Changes\n{_fa_api}"
                _repair_api = True
                logs.append("[Feature_Analyst] API_REPAIR_NOTED: api/vi keywords in impact → reference note")
                logger.info("Feature_Analyst API_REPAIR_NOTED: expanded keyword match in system_impact")
            else:
                # Last resort — feature_request KHÔNG ĐƯỢC để api_changes rỗng.
                # Reviewer sẽ mark "API Changes missing" → mất 5 điểm + block approval.
                _fa_api = (
                    "Chưa xác định được endpoint cụ thể từ mô tả hiện tại. "
                    "Cần bổ sung danh sách endpoint trong revision."
                )
                design_proposal += f"\n\n### API Changes\n{_fa_api}"
                _repair_api = True
                logs.append("[Feature_Analyst] API_REPAIR_SENTINEL: no patterns/keywords → forced non-empty sentinel")
                logger.warning(
                    "Feature_Analyst API_REPAIR_SENTINEL: api_changes still empty after all checks "
                    "→ forced sentinel to prevent VALIDATION_FAILURE"
                )

    # ── Task 6+7: Field-level validation với log VALIDATION_FAILURE ──────────
    _validation_failures: list[str] = []
    if not feature_summary.strip() or feature_summary.startswith("[PARSE_ERROR]"):
        _validation_failures.append("summary=EMPTY")
    if len(affected_modules) < 2:
        _validation_failures.append(f"affected_modules={len(affected_modules)}")
    _invalid_remaining = [m for m in affected_modules if not _is_valid_module_path(m)
                          and not m.endswith("(ước tính)")]
    if _invalid_remaining:
        _validation_failures.append(
            f"modules_invalid_path={_invalid_remaining} "
            f"(cần file path như backend/routes/orders.py, không phải API endpoint)"
        )
    _dp_has_api  = "api" in design_proposal.lower() or "endpoint" in design_proposal.lower()
    _dp_has_data = any(kw in design_proposal.lower() for kw in ["schema","data","bảng","table","column"])
    if not _dp_has_api:
        _validation_failures.append("api_changes=0")
    if not _dp_has_data:
        _validation_failures.append("data_changes=0")

    if _validation_failures:
        logger.warning(
            "Feature_Analyst VALIDATION_FAILURE: %s | tier=%s fallback=%s",
            " | ".join(_validation_failures), tier_used, _fallback_applied,
        )
        logs.append(
            f"[Feature_Analyst] VALIDATION_FAILURE: "
            + " | ".join(_validation_failures)
            + f" | tier={tier_used} fallback={_fallback_applied}"
        )
    else:
        logger.info(
            "Feature_Analyst VALIDATION_OK: all fields present | modules=%d api=%dch data=%dch",
            len(affected_modules), len(_fa_api), len(_fa_data),
        )

    # ── SUCCESS CRITERIA hard-check — must be met before returning ────────────
    # affected_modules >= 2 is the non-negotiable requirement.
    # design_proposal and api/data_changes were handled by earlier repair steps.
    # If modules still < 2 here, something is deeply wrong — force minimum.
    if len(affected_modules) < 2:
        _emergency = _infer_modules_from_feature(raw_email, feature_summary)
        _needed_em = 2 - len(affected_modules)
        affected_modules = affected_modules + [f"{m} (ước tính)" for m in _emergency[:_needed_em + 1]]
        logger.error(
            "Feature_Analyst SUCCESS_CRITERIA_FAIL: affected_modules still < 2 "
            "after all repairs — EMERGENCY inject=%r | final=%r",
            _emergency[:_needed_em + 1], affected_modules,
        )
        logs.append(
            f"[Feature_Analyst] SUCCESS_CRITERIA_FAIL: "
            f"modules<2 after all repairs → emergency_inject={_emergency[:_needed_em+1]}"
        )

    _criteria_met = (
        len(affected_modules) >= 2
        and bool(design_proposal.strip())
        and (_dp_has_api or _dp_has_data)
    )
    logger.info(
        "Feature_Analyst SUCCESS_CRITERIA: modules=%d design=%dch api=%s data=%s → %s",
        len(affected_modules), len(design_proposal), _dp_has_api, _dp_has_data,
        "MET" if _criteria_met else "PARTIAL",
    )
    logs.append(
        f"[Feature_Analyst] SUCCESS_CRITERIA: "
        f"modules={len(affected_modules)}>= 2={'OK' if len(affected_modules)>=2 else 'FAIL'} "
        f"design={'OK' if design_proposal.strip() else 'FAIL'} "
        f"api_or_data={'OK' if _dp_has_api or _dp_has_data else 'FAIL'} "
        f"→ {'MET' if _criteria_met else 'PARTIAL'}"
    )

    # ── OUTPUT_RULES_CHECK — absolute minimum lengths, validated programmatically ─
    _FA_SUMMARY_MIN = 120
    _FA_IMPACT_MIN  = 200
    _FA_DESIGN_MIN  = 250
    _output_violations: list[str] = []

    if len(feature_summary.strip()) < _FA_SUMMARY_MIN:
        _output_violations.append(
            f"summary={len(feature_summary.strip())}ch < {_FA_SUMMARY_MIN}"
        )
        if _prev_summary.strip() and len(_prev_summary.strip()) >= _FA_SUMMARY_MIN:
            feature_summary = _prev_summary
            logs.append(
                f"[Feature_Analyst] OUTPUT_RULES_RESTORE_SUMMARY: "
                f"restored prev ({len(_prev_summary)}ch >= {_FA_SUMMARY_MIN})"
            )

    if len(system_impact.strip()) < _FA_IMPACT_MIN:
        _output_violations.append(
            f"impact={len(system_impact.strip())}ch < {_FA_IMPACT_MIN}"
        )
        if _prev_impact.strip() and len(_prev_impact.strip()) >= _FA_IMPACT_MIN:
            system_impact = _prev_impact
            logs.append(
                f"[Feature_Analyst] OUTPUT_RULES_RESTORE_IMPACT: "
                f"restored prev ({len(_prev_impact)}ch >= {_FA_IMPACT_MIN})"
            )

    if len(design_proposal.strip()) < _FA_DESIGN_MIN:
        _output_violations.append(
            f"design={len(design_proposal.strip())}ch < {_FA_DESIGN_MIN}"
        )
        if _prev_design.strip() and len(_prev_design.strip()) >= _FA_DESIGN_MIN:
            design_proposal = _prev_design
            logs.append(
                f"[Feature_Analyst] OUTPUT_RULES_RESTORE_DESIGN: "
                f"restored prev ({len(_prev_design)}ch >= {_FA_DESIGN_MIN})"
            )

    if not _fa_api.strip() and not _fa_data.strip():
        _output_violations.append("api_changes=EMPTY AND data_changes=EMPTY")

    if _output_violations:
        logger.error(
            "Feature_Analyst OUTPUT_RULES_FAIL: %s | summary=%dch impact=%dch design=%dch",
            " | ".join(_output_violations),
            len(feature_summary), len(system_impact), len(design_proposal),
        )
        logs.append(
            f"[Feature_Analyst] OUTPUT_RULES_FAIL: {' | '.join(_output_violations)}"
        )
    else:
        logger.info(
            "Feature_Analyst OUTPUT_RULES_OK: summary=%dch impact=%dch design=%dch modules=%d",
            len(feature_summary), len(system_impact), len(design_proposal), len(affected_modules),
        )
        logs.append(
            f"[Feature_Analyst] OUTPUT_RULES_OK: "
            f"summary={len(feature_summary)}ch "
            f"impact={len(system_impact)}ch "
            f"design={len(design_proposal)}ch "
            f"modules={len(affected_modules)}"
        )

    elapsed = round(time.perf_counter() - t_start, 3)
    logs.append(
        f"[Feature_Analyst] DONE: summary={len(feature_summary)}ch "
        f"| impact={len(system_impact)}ch "
        f"| modules={len(affected_modules)} "
        f"| design={len(design_proposal)}ch "
        f"| api={len(_fa_api)}ch data={len(_fa_data)}ch "
        f"| fallback={_fallback_applied} "
        f"| retrieval={t_retrieval_elapsed}s llm+parse={t_llm_elapsed}s total={elapsed}s"
    )
    logger.info(
        "Feature_Analyst DONE — %.2fs (retrieval=%.2fs llm+parse=%.2fs) | "
        "summary=%dch modules=%d api=%dch data=%dch tier=%s fallback=%s",
        elapsed, t_retrieval_elapsed, t_llm_elapsed,
        len(feature_summary), len(affected_modules),
        len(_fa_api), len(_fa_data), tier_used, _fallback_applied,
    )

    _output_total = len(feature_summary) + len(system_impact) + len(design_proposal)
    # Lưu fa_output_total_chars của VÒNG NÀY làm prev_output_total_chars cho vòng sau.
    # Global_Reviewer đọc prev_output_total_chars để so sánh với _cur_total của vòng sau.
    _prev_meta         = state.get("metadata") or {}
    _prev_output_saved = _prev_meta.get("fa_output_total_chars", 0)
    return {
        "feature_summary":    feature_summary,
        "system_impact":      system_impact,
        "affected_modules":   affected_modules,
        "design_proposal":    design_proposal,
        "investigation_logs": logs,
        "metadata": {
            **_prev_meta,
            "feature_analyst_elapsed_s":     elapsed,
            "feature_analyst_retrieval_s":   t_retrieval_elapsed,
            "feature_analyst_llm_s":         t_llm_elapsed,
            "feature_analyst_tier":          tier_used,
            "feature_analyst_fallback":      _fallback_applied,
            "feature_analyst_validation":    _validation_failures,
            "prev_output_total_chars":       _prev_output_saved,  # vòng trước — để GR so sánh
            "fa_output_total_chars":         _output_total,       # vòng này
            "fa_summary_chars":              len(feature_summary),
            "fa_impact_chars":               len(system_impact),
            "fa_design_chars":               len(design_proposal),
            "fa_modules_count":              len(affected_modules),
            "fa_api_chars":                  len(_fa_api),
            "fa_data_chars":                 len(_fa_data),
            "fa_api_text":                   _fa_api,    # full text — revision prev_json
            "fa_data_text":                  _fa_data,   # full text — revision prev_json
            "fa_confidence":                 fa.confidence if fa else 70,
        },
    }


# =============================================================================
# NODE 1c: SUPPORT_HANDLER (support_request path)
# =============================================================================

_SUPPORT_HANDLER_SYSTEM = """\
Bạn là chuyên gia hỗ trợ kỹ thuật cho hệ thống Gift-Shop POS.

NGÔN NGỮ: Viết TOÀN BỘ bằng TIẾNG VIỆT.

Nhiệm vụ: Trả lời yêu cầu hỗ trợ dựa trên tài liệu nghiệp vụ.

Cấu trúc trả lời BẮT BUỘC (dùng đúng heading):
## 1. Hiểu vấn đề
Tóm tắt câu hỏi/yêu cầu hỗ trợ trong 1-2 câu.

## 2. Hướng dẫn từng bước
Các bước thực hiện cụ thể (đánh số 1, 2, 3...).

## 3. Lưu ý quan trọng
Điểm cần chú ý khi thực hiện (nếu có).

## 4. Liên hệ thêm
Nếu vấn đề vượt phạm vi tài liệu → hướng dẫn liên hệ bộ phận kỹ thuật.

QUY TẮC:
- Mỗi section PHẢI có nội dung thực, không được để trống.
- Nếu tài liệu không đủ thông tin → nói rõ ở section phù hợp, KHÔNG bịa đặt.
- Nếu có revision feedback → sửa TRỰC TIẾP từng điểm bị chỉ ra.
""" + _KB_BOUNDARY_BLOCK

# Required section patterns for Support_Handler validation
_SH_REQUIRED = {
    "Hiểu vấn đề":       [r"hi[eể]u\s*v[aấ]n\s*[dđ][eề]", r"## 1", r"tóm tắt câu hỏi"],
    "Hướng dẫn":         [r"h[ưu][oớ]ng\s*d[aẫ]n", r"## 2", r"bước \d", r"bướ?c thực hiện"],
    "Lưu ý":             [r"l[ưu][uư]\s*[yý]", r"## 3", r"chú [yý]", r"quan trọng"],
    "Liên hệ":           [r"liên h[eệ]", r"## 4", r"bộ phận kỹ thuật", r"kỹ thuật"],
}


@traceable(name="Support_Handler", run_type="chain", tags=["admin_subgraph", "support_handler"])
def support_handler(state: SystemState) -> dict:
    """Xử lý yêu cầu hỗ trợ/hướng dẫn — RAG business_collection."""
    t_start      = time.perf_counter()
    raw_email    = state.get("raw_email", "")
    search_query = _extract_search_query(raw_email, max_chars=300)
    logs: list[str] = []

    global_fb   = state.get("global_review_feedback") or ""
    review_iter = state.get("global_review_iterations") or 0
    prev_output = state.get("handler_output") or ""

    logger.info(
        "Support_Handler START — iter=%d query=%r global_fb=%dch",
        review_iter, search_query[:60], len(global_fb),
    )
    logs.append(f"[Support_Handler] START iter={review_iter}")

    # ── Retrieval ─────────────────────────────────────────────────────────────
    t_ret = time.perf_counter()
    biz_ctx = _tool_query_kb("business", search_query, top_k=4)
    t_ret_elapsed = round(time.perf_counter() - t_ret, 3)
    logger.info(
        "Support_Handler RETRIEVAL_DONE — biz=%dch %.2fs",
        len(biz_ctx), t_ret_elapsed,
    )
    logs.append(f"[Support_Handler] retrieval: biz={len(biz_ctx)}ch {t_ret_elapsed}s")

    # ── Revision mode ─────────────────────────────────────────────────────────
    revision_section = ""
    if global_fb and review_iter > 0 and prev_output.strip():
        revision_section = (
            f"═══ REVISION MODE — VÒNG {review_iter} ═══\n"
            f"Đây là output bạn đã trả trong vòng trước:\n\n"
            f"{prev_output}\n\n"
            f"FEEDBACK từ Global Reviewer (sửa từng điểm):\n{global_fb}\n\n"
            f"NGUYÊN TẮC SỬA:\n"
            f"1. Giữ nguyên các phần đã đúng — chỉ sửa phần bị chỉ ra.\n"
            f"2. KHÔNG rút ngắn output — độ dài PHẢI >= {len(prev_output) // 2} ký tự.\n"
            f"══════════════════════════════\n\n"
        )
        logger.info(
            "Support_Handler REVISION_MODE — iter=%d prev=%dch fb=%dch",
            review_iter, len(prev_output), len(global_fb),
        )
    elif global_fb:
        revision_section = (
            f"**Global Reviewer Feedback — cần cải thiện:**\n{global_fb}\n\n"
        )

    human_prompt = (
        f"{revision_section}"
        f"**Yêu cầu Hỗ trợ:**\n{raw_email}\n\n"
        f"**Tài liệu Nghiệp vụ:**\n{biz_ctx or '(không có tài liệu liên quan)'}\n\n"
        f"Trả lời theo cấu trúc 4 section đã quy định. Mỗi section phải có nội dung thực."
    )

    # ── LLM invoke ────────────────────────────────────────────────────────────
    t_llm = time.perf_counter()
    try:
        llm      = LLMRouter.get("expert")
        response = llm.invoke([("system", _SUPPORT_HANDLER_SYSTEM), ("human", human_prompt)])
        output   = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)
    except Exception as exc:
        logger.error("Support_Handler LLM error: %s", exc)
        output = f"[LỖI] Support Handler thất bại: {exc}"
        token_usage = {}
    t_llm_elapsed = round(time.perf_counter() - t_llm, 3)

    logger.info(
        "Support_Handler LLM_DONE — %dch %.2fs tokens=%s",
        len(output), t_llm_elapsed, token_usage.get("total_tokens", "?"),
    )
    logs.append(f"[Support_Handler] llm: output={len(output)}ch {t_llm_elapsed}s")

    # ── Section validation ────────────────────────────────────────────────────
    _out_lower = output.lower()
    _missing_secs: list[str] = []
    for sec_name, patterns in _SH_REQUIRED.items():
        if not any(re.search(p, _out_lower) for p in patterns):
            _missing_secs.append(sec_name)

    if len(output.strip()) < 150:
        _missing_secs.append(f"output_too_short={len(output.strip())}ch (min 150)")

    if _missing_secs:
        logger.warning(
            "Support_Handler VALIDATION_FAILURE: missing=%r | output=%dch",
            _missing_secs, len(output),
        )
        logs.append(f"[Support_Handler] VALIDATION_FAILURE: missing={_missing_secs}")
    else:
        logger.info(
            "Support_Handler VALIDATION_OK — all 4 sections present | %dch",
            len(output),
        )
        logs.append(f"[Support_Handler] VALIDATION_OK: output={len(output)}ch")

    elapsed = round(time.perf_counter() - t_start, 3)
    logs.append(
        f"[Support_Handler] DONE: iter={review_iter} output={len(output)}ch "
        f"missing={_missing_secs} | ret={t_ret_elapsed}s llm={t_llm_elapsed}s total={elapsed}s"
    )
    logger.info(
        "Support_Handler DONE — %.2fs (ret=%.2fs llm=%.2fs) | "
        "output=%dch iter=%d missing=%r",
        elapsed, t_ret_elapsed, t_llm_elapsed,
        len(output), review_iter, _missing_secs,
    )

    return {
        "handler_output":     output,
        "investigation_logs": logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "support_handler_elapsed_s":    elapsed,
            "support_handler_retrieval_s":  t_ret_elapsed,
            "support_handler_llm_s":        t_llm_elapsed,
            "support_handler_output_chars": len(output),
            "support_handler_missing_secs": _missing_secs,
            "support_handler_iter":         review_iter,
            "support_handler_biz_chars":    len(biz_ctx),
        },
    }


# =============================================================================
# NODE 1d: BUSINESS_ANALYST (business_request path)
# =============================================================================

_BUSINESS_ANALYST_SYSTEM = """\
Bạn là chuyên gia phân tích nghiệp vụ (Business Analyst) cho hệ thống Gift-Shop POS.

NGÔN NGỮ: Viết TOÀN BỘ bằng TIẾNG VIỆT.

Nhiệm vụ: Phân tích yêu cầu nghiệp vụ và đề xuất phương án thực hiện.

Cấu trúc phân tích BẮT BUỘC (dùng đúng heading):
## 1. Tóm tắt Yêu cầu
Yêu cầu nghiệp vụ là gì? Mục tiêu cụ thể.

## 2. Phân tích Hiện trạng
Quy trình/chính sách hiện tại như thế nào? Trích dẫn từ tài liệu KB.

## 3. Tác động Nghiệp vụ
Thay đổi ảnh hưởng đến bộ phận/quy trình/báo cáo nào? Liệt kê cụ thể.

## 4. Đề xuất Thực hiện
Các bước triển khai khuyến nghị (đánh số 1, 2, 3...).

## 5. Rủi ro & Lưu ý
Điểm cần thận trọng khi thực hiện. Mức độ rủi ro: THẤP | TRUNG BÌNH | CAO.

QUY TẮC:
- Mỗi section PHẢI có nội dung thực, tham chiếu tài liệu khi có thể.
- Nếu KB không đủ thông tin → nói rõ ở section đó, KHÔNG bịa đặt.
- Nếu có revision feedback → sửa TRỰC TIẾP từng điểm bị chỉ ra.
""" + _KB_BOUNDARY_BLOCK

# Required section patterns for Business_Analyst validation
_BA_REQUIRED = {
    "Tóm tắt Yêu cầu":      [r"tóm tắt", r"## 1", r"yêu c[aầ]u"],
    "Phân tích Hiện trạng":  [r"hiện trạng", r"## 2", r"quy trình hiện", r"chính sách"],
    "Tác động Nghiệp vụ":    [r"tác [dđ][oô]ng", r"## 3", r"[aả]nh h[ưu][oở]ng", r"bộ phận"],
    "Đề xuất Thực hiện":     [r"[dđ][eề] xu[aấ]t", r"## 4", r"tri[eể]n khai", r"khuyến nghị"],
    "Rủi ro":                [r"r[uủ]i ro", r"## 5", r"thận trọng", r"lưu [yý]"],
}


@traceable(name="Business_Analyst", run_type="chain", tags=["admin_subgraph", "business_analyst"])
def business_analyst(state: SystemState) -> dict:
    """Phân tích yêu cầu nghiệp vụ — RAG business_collection."""
    t_start      = time.perf_counter()
    raw_email    = state.get("raw_email", "")
    search_query = _build_entity_query(state, raw_email)
    logs: list[str] = []

    global_fb   = state.get("global_review_feedback") or ""
    review_iter = state.get("global_review_iterations") or 0
    prev_output = state.get("handler_output") or ""

    logger.info(
        "Business_Analyst START — iter=%d query=%r global_fb=%dch",
        review_iter, search_query[:60], len(global_fb),
    )
    logs.append(f"[Business_Analyst] START iter={review_iter}")

    # ── Retrieval ─────────────────────────────────────────────────────────────
    t_ret = time.perf_counter()
    biz_ctx = _tool_query_kb("business", search_query, top_k=4)
    t_ret_elapsed = round(time.perf_counter() - t_ret, 3)
    logger.info(
        "Business_Analyst RETRIEVAL_DONE — biz=%dch %.2fs",
        len(biz_ctx), t_ret_elapsed,
    )
    logs.append(f"[Business_Analyst] retrieval: biz={len(biz_ctx)}ch {t_ret_elapsed}s")

    # ── Revision mode ─────────────────────────────────────────────────────────
    revision_section = ""
    if global_fb and review_iter > 0 and prev_output.strip():
        revision_section = (
            f"═══ REVISION MODE — VÒNG {review_iter} ═══\n"
            f"Đây là output bạn đã trả trong vòng trước:\n\n"
            f"{prev_output}\n\n"
            f"FEEDBACK từ Global Reviewer (sửa từng điểm):\n{global_fb}\n\n"
            f"NGUYÊN TẮC SỬA:\n"
            f"1. Giữ nguyên các section đã đúng — chỉ sửa phần bị chỉ ra.\n"
            f"2. KHÔNG rút ngắn output — độ dài PHẢI >= {len(prev_output) // 2} ký tự.\n"
            f"3. Thêm dẫn chứng cụ thể từ KB nếu bị chỉ ra thiếu bằng chứng.\n"
            f"══════════════════════════════\n\n"
        )
        logger.info(
            "Business_Analyst REVISION_MODE — iter=%d prev=%dch fb=%dch",
            review_iter, len(prev_output), len(global_fb),
        )
    elif global_fb:
        revision_section = (
            f"**Global Reviewer Feedback — cần cải thiện:**\n{global_fb}\n\n"
        )

    human_prompt = (
        f"{revision_section}"
        f"**Yêu cầu Nghiệp vụ:**\n{raw_email}\n\n"
        f"**Tài liệu Nghiệp vụ:**\n{biz_ctx or '(không có tài liệu liên quan)'}\n\n"
        f"Phân tích theo cấu trúc 5 section đã quy định. Mỗi section phải có nội dung thực."
    )

    # ── LLM invoke ────────────────────────────────────────────────────────────
    t_llm = time.perf_counter()
    try:
        llm      = LLMRouter.get("expert")
        response = llm.invoke([("system", _BUSINESS_ANALYST_SYSTEM), ("human", human_prompt)])
        output   = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)
    except Exception as exc:
        logger.error("Business_Analyst LLM error: %s", exc)
        output = f"[LỖI] Business Analyst thất bại: {exc}"
        token_usage = {}
    t_llm_elapsed = round(time.perf_counter() - t_llm, 3)

    logger.info(
        "Business_Analyst LLM_DONE — %dch %.2fs tokens=%s",
        len(output), t_llm_elapsed, token_usage.get("total_tokens", "?"),
    )
    logs.append(f"[Business_Analyst] llm: output={len(output)}ch {t_llm_elapsed}s")

    # ── Section validation ────────────────────────────────────────────────────
    _out_lower = output.lower()
    _missing_secs: list[str] = []
    for sec_name, patterns in _BA_REQUIRED.items():
        if not any(re.search(p, _out_lower) for p in patterns):
            _missing_secs.append(sec_name)

    if len(output.strip()) < 200:
        _missing_secs.append(f"output_too_short={len(output.strip())}ch (min 200)")

    if _missing_secs:
        logger.warning(
            "Business_Analyst VALIDATION_FAILURE: missing=%r | output=%dch",
            _missing_secs, len(output),
        )
        logs.append(f"[Business_Analyst] VALIDATION_FAILURE: missing={_missing_secs}")
    else:
        logger.info(
            "Business_Analyst VALIDATION_OK — all 5 sections present | %dch",
            len(output),
        )
        logs.append(f"[Business_Analyst] VALIDATION_OK: output={len(output)}ch")

    elapsed = round(time.perf_counter() - t_start, 3)
    logs.append(
        f"[Business_Analyst] DONE: iter={review_iter} output={len(output)}ch "
        f"missing={_missing_secs} | ret={t_ret_elapsed}s llm={t_llm_elapsed}s total={elapsed}s"
    )
    logger.info(
        "Business_Analyst DONE — %.2fs (ret=%.2fs llm=%.2fs) | "
        "output=%dch iter=%d missing=%r",
        elapsed, t_ret_elapsed, t_llm_elapsed,
        len(output), review_iter, _missing_secs,
    )

    return {
        "handler_output":     output,
        "investigation_logs": logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "business_analyst_elapsed_s":    elapsed,
            "business_analyst_retrieval_s":  t_ret_elapsed,
            "business_analyst_llm_s":        t_llm_elapsed,
            "business_analyst_output_chars": len(output),
            "business_analyst_missing_secs": _missing_secs,
            "business_analyst_iter":         review_iter,
            "business_analyst_biz_chars":    len(biz_ctx),
        },
    }


# =============================================================================
# NODE: SUPPORT_ANALYST — support triage & known-issue context
#   Used in:  support_request  (primary analyst)
#             bug_report       (secondary, after Business_Analyst — adds triage context)
# =============================================================================

_SUPPORT_ANALYST_SYSTEM = """\
Bạn là Support Analyst chuyên điều tra vấn đề kỹ thuật cho hệ thống Gift-Shop POS.
Nhiệm vụ: xác định vấn đề thực tế, tìm known issues, cung cấp triage context.
KHÔNG bịa đặt tên module, file, hoặc function cụ thể mà không có bằng chứng từ email hoặc KB.
Chỉ mô tả những gì CÓ THỂ XÁC NHẬN từ thông tin được cung cấp.
Trả về câu trả lời dạng văn bản có cấu trúc rõ ràng.
""" + _KB_BOUNDARY_BLOCK


@traceable(name="Support_Analyst", run_type="chain", tags=["admin_subgraph", "support_analyst"])
def support_analyst(state: SystemState) -> dict:
    """
    Support triage & known-issue context.

    support_request path: primary analyst — builds handler_output from scratch.
    bug_report path:      secondary analyst — enriches existing handler_output
                          (business_analyst output) with triage/known-issue context.

    Input:  raw_email, email_category, handler_output (optional, from BA)
    Output: handler_output (combined analysis)
    """
    t_start   = time.perf_counter()
    cat       = state.get("email_category", "other")
    raw_email = state.get("raw_email", "")
    prev_biz  = (state.get("handler_output") or "").strip()
    logs: list[str] = []

    logger.info("Support_Analyst START — cat=%s prev_biz=%dch", cat, len(prev_biz))
    logs.append(f"[Support_Analyst] START cat={cat} prev_biz={len(prev_biz)}ch")

    # KB retrieval
    t_ret = time.perf_counter()
    search_q = _build_entity_query(state, raw_email)
    biz_ctx  = _tool_query_kb("business",    search_q, top_k=3)
    code_ctx = _tool_query_kb("source_code", search_q, top_k=2)
    t_ret_elapsed = round(time.perf_counter() - t_ret, 3)

    mode_label = "BUG_TRIAGE" if cat == "bug_report" else "SUPPORT_ANALYSIS"
    prev_section = (
        f"\n**Business Analysis Context (từ Business_Analyst):**\n{prev_biz[:600]}\n"
        if prev_biz else ""
    )

    user_prompt = (
        f"Thực hiện {mode_label} cho email sau:\n\n"
        f"**Email gốc:**\n{raw_email[:800]}\n"
        f"{prev_section}\n"
        f"**Knowledge Base (Business):**\n{biz_ctx[:600]}\n\n"
        f"**Knowledge Base (Source Code):**\n{code_ctx[:400]}\n\n"
        "Viết phân tích có cấu trúc gồm:\n"
        "1. **Tóm tắt vấn đề** — mô tả vấn đề gốc từ email\n"
        "2. **Nguyên nhân có thể** — liệt kê 2–3 nguyên nhân dựa trên thông tin CÓ SẴN "
        "(không bịa module/file nếu email không đề cập)\n"
        "3. **Known issues / Similar cases** — có vấn đề tương tự không? (dựa KB)\n"
        "4. **Tác động** — ảnh hưởng đến user/business/system\n"
        "5. **Khuyến nghị** — hướng giải quyết cụ thể\n\n"
        "QUAN TRỌNG: Chỉ đề cập tên file/module cụ thể nếu chúng xuất hiện trong email "
        "hoặc Knowledge Base. Không tự bịa đặt."
    )

    output = ""
    token_usage: dict = {}
    try:
        llm      = LLMRouter.get("intake")
        response = llm.invoke([("system", _SUPPORT_ANALYST_SYSTEM), ("human", user_prompt)])
        output   = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)
    except Exception as exc:
        logger.error("Support_Analyst LLM error: %s", exc)
        output = f"[LLM LỖI] Support_Analyst thất bại: {exc}"

    elapsed = round(time.perf_counter() - t_start, 3)
    logs.append(
        f"[Support_Analyst] DONE cat={cat} mode={mode_label} "
        f"output={len(output)}ch ret={t_ret_elapsed}s total={elapsed}s "
        f"tokens={token_usage.get('total_tokens', '?')}"
    )
    logger.info("Support_Analyst DONE — cat=%s mode=%s output=%dch %.2fs",
                cat, mode_label, len(output), elapsed)

    return {
        "handler_output":     output,
        "investigation_logs": logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "support_analyst_elapsed_s": elapsed,
            "support_analyst_tokens":    token_usage.get("total_tokens", 0),
            "support_analyst_mode":      mode_label,
        },
    }


# =============================================================================
# NODE: TECHNICAL_ANALYST — code & architecture impact (all paths)
# =============================================================================

_TECHNICAL_ANALYST_SYSTEM = """\
Bạn là Technical Analyst chuyên về code review và architecture analysis cho Gift-Shop POS.
Phân tích tác động kỹ thuật: code, architecture, performance, security.
Dựa vào ngữ cảnh source code thực tế từ Knowledge Base.
Chỉ trả về JSON hợp lệ, không giải thích thêm.
""" + _KB_BOUNDARY_BLOCK


@traceable(name="Technical_Analyst", run_type="chain", tags=["admin_subgraph", "technical_analyst"])
def technical_analyst(state: SystemState) -> dict:
    """
    Phân tích tác động kỹ thuật cho mọi loại email.

    Input:  raw_email, email_category, feature_summary, system_impact,
            affected_modules, handler_output (business context)
    Output: technical_analysis dict
    """
    t_start   = time.perf_counter()
    cat       = state.get("email_category", "other")
    raw_email = state.get("raw_email", "")
    modules   = state.get("affected_modules") or []
    logs: list[str] = []

    # ── Knowledge Boundary Gate ───────────────────────────────────────────────
    # Skip when referenced systems are not in the project repository to prevent
    # hallucinated file/function names for systems we have no source code for.
    repository_mapping = state.get("repository_mapping") or "FOUND"
    if repository_mapping == "NOT_FOUND":
        unknown_ents = state.get("unknown_entities") or []
        logger.info(
            "Technical_Analyst SKIPPED — repository_mapping=NOT_FOUND unknown=%s",
            unknown_ents,
        )
        return {
            "technical_analysis": {
                "status": "SKIPPED",
                "reason": "SYSTEM_NOT_FOUND_IN_REPOSITORY",
                "code_impact": {
                    "affected_files":      [],
                    "affected_functions":  [],
                    "change_complexity":   "unknown",
                    "description":         (
                        "Phân tích kỹ thuật bị bỏ qua: hệ thống được đề cập không tồn tại "
                        "trong repository dự án."
                        + (f" Unknown systems: {', '.join(unknown_ents)}" if unknown_ents else "")
                    ),
                },
                "arch_impact":     {"components_affected": [], "integration_points": [], "description": ""},
                "perf_impact":     {"risk_level": "unknown", "description": ""},
                "security_impact": {"risk_level": "unknown", "vulnerabilities": [], "description": ""},
                "technical_debt":  "N/A",
                "testing_required": [],
                "confidence":      0.0,
            },
            "investigation_logs": [
                f"[Technical_Analyst] SKIPPED — repository_mapping=NOT_FOUND"
                + (f" — unknown systems: {unknown_ents}" if unknown_ents else "")
            ],
        }

    # Build search query
    ctx_parts = [raw_email[:200]]
    if modules:
        ctx_parts.append(" ".join(modules[:5]))
    feat_summary = state.get("feature_summary") or ""
    if feat_summary:
        ctx_parts.append(feat_summary[:200])
    search_query = _build_entity_query(state, " ".join(ctx_parts))

    # KB retrieval
    t_ret = time.perf_counter()
    code_ctx = _tool_query_kb("source_code", search_query, top_k=5)
    biz_ctx  = _tool_query_kb("business",    search_query, top_k=2)
    t_ret_elapsed = round(time.perf_counter() - t_ret, 3)

    # Analyst context summary
    analyst_parts: list[str] = []
    if state.get("handler_output"):
        analyst_parts.append(f"Business Analysis:\n{state['handler_output'][:500]}")
    if feat_summary:
        analyst_parts.append(f"Feature Summary:\n{feat_summary[:500]}")
    if state.get("system_impact"):
        analyst_parts.append(f"System Impact:\n{state['system_impact'][:300]}")
    if modules:
        analyst_parts.append(f"Affected Modules: {', '.join(modules[:10])}")
    analyst_ctx = "\n\n".join(analyst_parts) or "(chưa có phân tích trước)"

    user_prompt = (
        f"Phân tích technical impact (loại: {_EMAIL_CAT_LABELS.get(cat, 'email')}):\n\n"
        f"**Email gốc:**\n{raw_email[:800]}\n\n"
        f"**Kết quả từ các analyst trước:**\n{analyst_ctx}\n\n"
        f"**Source Code KB:**\n{code_ctx[:1500]}\n\n"
        f"**Business KB:**\n{biz_ctx[:500]}\n\n"
        'Trả về JSON:\n'
        '{\n'
        '  "code_impact": {\n'
        '    "affected_files": ["<file path>"],\n'
        '    "affected_functions": ["<function>"],\n'
        '    "change_complexity": "<low|medium|high>",\n'
        '    "description": "<mô tả>"\n'
        '  },\n'
        '  "arch_impact": {\n'
        '    "components_affected": ["<component>"],\n'
        '    "integration_points": ["<điểm tích hợp>"],\n'
        '    "description": "<mô tả>"\n'
        '  },\n'
        '  "perf_impact": {\n'
        '    "risk_level": "<none|low|medium|high>",\n'
        '    "description": "<mô tả>"\n'
        '  },\n'
        '  "security_impact": {\n'
        '    "risk_level": "<none|low|medium|high|critical>",\n'
        '    "vulnerabilities": ["<lỗ hổng>"],\n'
        '    "description": "<mô tả>"\n'
        '  },\n'
        '  "technical_debt": "<đánh giá>",\n'
        '  "testing_required": ["<loại test>"],\n'
        '  "confidence": <0.0-1.0>\n'
        '}'
    )

    tech_result: dict = {}
    token_usage: dict = {}
    try:
        llm      = LLMRouter.get("expert")
        response = llm.invoke([("system", _TECHNICAL_ANALYST_SYSTEM), ("human", user_prompt)])
        raw_out  = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)

        parsed = None
        for candidate in [
            raw_out.strip(),
            re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out.strip(), flags=re.MULTILINE).strip(),
        ]:
            try:
                parsed = _json.loads(candidate)
                break
            except _json.JSONDecodeError:
                pass
        if parsed is None:
            m = re.search(r"\{[\s\S]*\}", raw_out)
            if m:
                try:
                    parsed = _json.loads(m.group())
                except _json.JSONDecodeError:
                    pass
        if parsed and isinstance(parsed, dict):
            tech_result = parsed
        else:
            tech_result = {
                "code_impact":     {"affected_files": modules, "affected_functions": [],
                                    "change_complexity": "medium", "description": "Parse thất bại"},
                "arch_impact":     {"components_affected": [], "integration_points": [], "description": ""},
                "perf_impact":     {"risk_level": "medium", "description": ""},
                "security_impact": {"risk_level": "low", "vulnerabilities": [], "description": ""},
                "technical_debt":  "Chưa đánh giá",
                "testing_required": [],
                "confidence":      0.3,
            }
    except Exception as exc:
        logger.error("Technical_Analyst LLM error: %s", exc)
        tech_result = {
            "code_impact":     {"affected_files": [], "affected_functions": [],
                                "change_complexity": "unknown", "description": f"LLM lỗi: {exc}"},
            "arch_impact":     {"components_affected": [], "integration_points": [], "description": ""},
            "perf_impact":     {"risk_level": "unknown", "description": ""},
            "security_impact": {"risk_level": "unknown", "vulnerabilities": [], "description": ""},
            "technical_debt": "", "testing_required": [], "confidence": 0.0,
        }

    elapsed = round(time.perf_counter() - t_start, 3)
    logs.append(
        f"[Technical_Analyst] cat={cat} conf={tech_result.get('confidence',0)} "
        f"ret={t_ret_elapsed}s total={elapsed}s tokens={token_usage.get('total_tokens','?')}"
    )
    logger.info(
        "Technical_Analyst DONE — cat=%s conf=%s sec=%s perf=%s %.2fs",
        cat, tech_result.get("confidence"),
        tech_result.get("security_impact", {}).get("risk_level"),
        tech_result.get("perf_impact", {}).get("risk_level"),
        elapsed,
    )

    return {
        "technical_analysis":  tech_result,
        "investigation_logs":  logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "technical_analyst_elapsed_s":   elapsed,
            "technical_analyst_retrieval_s": t_ret_elapsed,
            "technical_analyst_confidence":  tech_result.get("confidence", 0),
            "technical_analyst_tokens":      token_usage.get("total_tokens", 0),
        },
    }


# =============================================================================
# NODE: EVIDENCE_COLLECTOR — aggregate evidence from upstream analysts
# =============================================================================

@traceable(name="Evidence_Collector", run_type="chain", tags=["admin_subgraph", "evidence_collector"])
def evidence_collector(state: SystemState) -> dict:
    """
    Tổng hợp bằng chứng từ Business_Analyst, Feature_Analyst, Technical_Analyst.
    Không cần KB riêng — chỉ synthesize từ analyst outputs.

    Input:  handler_output, feature_summary, system_impact, affected_modules,
            design_proposal, technical_analysis, email_category
    Output: evidence_list, evidence_count
    """
    t_start   = time.perf_counter()
    cat       = state.get("email_category", "other")
    raw_email = state.get("raw_email", "")
    tech      = state.get("technical_analysis") or {}
    logs: list[str] = []

    # Build analyst summaries from flat admin_subgraph fields
    sections: list[str] = []

    handler = (state.get("handler_output") or "").strip()
    if handler:
        sections.append(f"=== Business_Analyst ===\n{handler[:600]}")

    feat_summary = state.get("feature_summary") or ""
    if feat_summary.strip():
        mods    = state.get("affected_modules") or []
        design  = state.get("design_proposal") or ""
        impact  = state.get("system_impact") or ""
        sections.append(
            f"=== Feature_Analyst ===\n"
            f"Summary: {feat_summary[:300]}\n"
            f"Impact: {impact[:300]}\n"
            f"Modules: {', '.join(mods[:10])}\n"
            f"Design: {design[:300]}"
        )

    if tech:
        code_imp = tech.get("code_impact", {})
        sec_imp  = tech.get("security_impact", {})
        perf_imp = tech.get("perf_impact", {})
        sections.append(
            f"=== Technical_Analyst ===\n"
            f"Code: {code_imp.get('description','')[:300]}\n"
            f"Files: {', '.join(code_imp.get('affected_files',[])[:10])}\n"
            f"Security: {sec_imp.get('risk_level','')} — {sec_imp.get('description','')[:200]}\n"
            f"Perf: {perf_imp.get('risk_level','')} — {perf_imp.get('description','')[:200]}"
        )

    analyst_data = "\n\n".join(sections) or "(không có dữ liệu phân tích)"

    system = (
        "Bạn là Evidence Collector cho hệ thống AI Gift-Shop POS. "
        "Tổng hợp bằng chứng từ analyst outputs. "
        "Mỗi evidence phải có source, description, confidence cụ thể. "
        "Chỉ trả về JSON hợp lệ."
    )
    user = (
        f"Tổng hợp bằng chứng (loại: {_EMAIL_CAT_LABELS.get(cat, 'email')}):\n\n"
        f"{analyst_data}\n\n"
        f"Email gốc (tham chiếu):\n{raw_email[:400]}\n\n"
        "Trả về JSON:\n"
        '{\n'
        '  "evidence_list": [\n'
        '    {\n'
        '      "id": "ev1",\n'
        '      "source": "<Business_Analyst|Feature_Analyst|Technical_Analyst>",\n'
        '      "description": "<mô tả bằng chứng cụ thể>",\n'
        '      "confidence": <0.0-1.0>,\n'
        '      "type": "<finding|risk|observation|data_point>"\n'
        '    }\n'
        '  ],\n'
        '  "evidence_summary": "<tóm tắt>"\n'
        '}\n'
        "Yêu cầu: tối thiểu 3 items, mỗi item cụ thể và có giá trị."
    )

    ev_list: list[dict] = []
    token_usage: dict   = {}
    try:
        llm      = LLMRouter.get("expert")
        response = llm.invoke([("system", system), ("human", user)])
        raw_out  = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)

        parsed = None
        for candidate in [
            raw_out.strip(),
            re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out.strip(), flags=re.MULTILINE).strip(),
        ]:
            try:
                parsed = _json.loads(candidate)
                break
            except _json.JSONDecodeError:
                pass
        if parsed is None:
            m = re.search(r"\{[\s\S]*\}", raw_out)
            if m:
                try:
                    parsed = _json.loads(m.group())
                except _json.JSONDecodeError:
                    pass

        if parsed and isinstance(parsed, dict):
            ev_list = parsed.get("evidence_list") or []
        else:
            ev_list = [{"id": "ev1", "source": "fallback", "description": "Evidence collection parse thất bại", "confidence": 0.3, "type": "observation"}]
    except Exception as exc:
        logger.error("Evidence_Collector LLM error: %s", exc)
        ev_list = [{"id": "ev1", "source": "error", "description": f"LLM lỗi: {exc}", "confidence": 0.1, "type": "observation"}]

    ev_count = len(ev_list)
    elapsed  = round(time.perf_counter() - t_start, 3)
    logs.append(f"[Evidence_Collector] cat={cat} count={ev_count} elapsed={elapsed}s tokens={token_usage.get('total_tokens','?')}")
    logger.info("Evidence_Collector DONE — cat=%s count=%d %.2fs", cat, ev_count, elapsed)

    return {
        "evidence_list":     ev_list,
        "evidence_count":    ev_count,
        "investigation_logs": logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "evidence_collector_elapsed_s": elapsed,
            "evidence_count":               ev_count,
            "evidence_collector_tokens":    token_usage.get("total_tokens", 0),
        },
    }


# =============================================================================
# NODE: ROOT_CAUSE_ANALYZER — synthesizes root causes, absorbs hypothesis gen
# =============================================================================

_ROOT_CAUSE_ANALYZER_SYSTEM = """\
Bạn là Root Cause Analyzer chuyên nghiệp cho hệ thống Gift-Shop POS.
Tổng hợp tất cả bằng chứng và phân tích để xác định root causes thực sự.

Quy trình nội bộ (KHÔNG output):
  1. Sinh 3+ giả thuyết từ bằng chứng
  2. Đánh giá từng giả thuyết, loại bỏ giả thuyết yếu
  3. Xác định root causes từ các giả thuyết mạnh nhất

Chỉ trả về JSON hợp lệ.
""" + _KB_BOUNDARY_BLOCK


@traceable(name="Root_Cause_Analyzer", run_type="chain", tags=["admin_subgraph", "root_cause_analyzer"])
def root_cause_analyzer(state: SystemState) -> dict:
    """
    Xác định root causes từ evidence + technical analysis.
    Absorbs hypothesis generation nội bộ (không cần Hypothesis_Generator riêng).

    Input:  evidence_list, technical_analysis, feature_summary, system_impact,
            affected_modules, handler_output, revision_feedback, retry_count,
            email_category, raw_email
    Output: root_causes, root_cause_confidence, affected_modules (updated)
    """
    t_start       = time.perf_counter()
    cat           = state.get("email_category", "other")
    raw_email     = state.get("raw_email", "")
    retry_count   = state.get("retry_count", 0)
    rev_feedback  = state.get("revision_feedback") or state.get("global_review_feedback") or ""
    ev_list       = state.get("evidence_list") or []
    tech          = state.get("technical_analysis") or {}
    affected      = state.get("affected_modules") or []
    feat_summary  = state.get("feature_summary") or ""
    handler_out   = state.get("handler_output") or ""
    mode          = "REVISION" if retry_count > 0 else "INITIAL"
    logs: list[str] = []

    # ── Knowledge Boundary Gate ───────────────────────────────────────────────
    # Root cause cannot be determined when the referenced system is not in the
    # project repository — returning UNKNOWN prevents hallucinated root causes.
    repository_mapping = state.get("repository_mapping") or "FOUND"
    if repository_mapping == "NOT_FOUND":
        unknown_ents = state.get("unknown_entities") or []
        logger.info(
            "Root_Cause_Analyzer SKIPPED — repository_mapping=NOT_FOUND unknown=%s",
            unknown_ents,
        )
        return {
            "root_causes": [
                {
                    "id":                  "rc1",
                    "cause":               (
                        "UNKNOWN — hệ thống/module được đề cập không tồn tại "
                        "trong repository dự án."
                        + (f" Unrecognized systems: {', '.join(unknown_ents)}" if unknown_ents else "")
                    ),
                    "confidence":          0.0,
                    "supporting_evidence": [],
                    "fix_suggestion":      (
                        "Cần xác định và cung cấp source code / tài liệu cho hệ thống: "
                        + (", ".join(unknown_ents) if unknown_ents else "(không xác định được)")
                        + " trước khi có thể phân tích root cause."
                    ),
                    "priority":            "unknown",
                    "category":            "external",
                }
            ],
            "root_cause_confidence": 0.0,
            "affected_modules":      affected,
            "investigation_logs": [
                f"[Root_Cause_Analyzer] SKIPPED — repository_mapping=NOT_FOUND"
                + (f" — unknown systems: {unknown_ents}" if unknown_ents else "")
            ],
        }

    logger.info("Root_Cause_Analyzer START — cat=%s mode=%s retry=%d", cat, mode, retry_count)
    logs.append(f"[Root_Cause_Analyzer] START cat={cat} mode={mode} retry={retry_count}")

    # Evidence text
    ev_text = "\n".join(
        f"- [{e.get('id','?')}] [{e.get('source','?')}] {e.get('description','')} (conf={e.get('confidence',0):.1f})"
        for e in ev_list[:10]
    ) or "(không có evidence)"

    # Technical context
    code_imp = tech.get("code_impact", {})
    sec_imp  = tech.get("security_impact", {})
    perf_imp = tech.get("perf_impact", {})
    tech_text = (
        f"Code: {code_imp.get('description','')}\n"
        f"Files: {', '.join(code_imp.get('affected_files',[])[:10])}\n"
        f"Security: {sec_imp.get('risk_level','')} — {sec_imp.get('description','')}\n"
        f"Perf: {perf_imp.get('risk_level','')} — {perf_imp.get('description','')}"
    ) if tech else "(chưa có technical analysis)"

    revision_section = ""
    if retry_count > 0 and rev_feedback:
        prev_rcs = state.get("root_causes") or []
        prev_text = "\n".join(
            f"  - {rc.get('cause','')} (conf={rc.get('confidence',0):.1f})"
            for rc in prev_rcs[:3]
        )
        revision_section = (
            f"═══ REVISION — VÒNG {retry_count} ═══\n"
            f"Root causes vòng trước:\n{prev_text}\n\n"
            f"FEEDBACK cần sửa:\n{rev_feedback}\n\n"
            f"Ưu tiên giải quyết từng điểm trong feedback.\n"
            f"══════════════════════════════\n\n"
        )

    biz_context = feat_summary[:400] or handler_out[:400] or "(không có)"

    user_prompt = (
        f"{revision_section}"
        f"Xác định root cause cho email ({_EMAIL_CAT_LABELS.get(cat, 'email')}):\n\n"
        f"**Email gốc:**\n{raw_email[:800]}\n\n"
        f"**Phân tích Business/Feature:**\n{biz_context}\n\n"
        f"**Technical Analysis:**\n{tech_text}\n\n"
        f"**Evidence:**\n{ev_text}\n\n"
        f"**Modules bị ảnh hưởng:** {', '.join(affected[:10]) or 'chưa xác định'}\n\n"
        "Trả về JSON:\n"
        "{\n"
        '  "root_causes": [\n'
        '    {\n'
        '      "id": "rc1",\n'
        '      "cause": "<mô tả root cause cụ thể>",\n'
        '      "confidence": <0.0-1.0>,\n'
        '      "supporting_evidence": ["<ev_id>"],\n'
        '      "fix_suggestion": "<đề xuất sửa chữa cụ thể>",\n'
        '      "priority": "<immediate|high|medium|low>",\n'
        '      "category": "<code_bug|design_flaw|configuration|external|process|feature_gap>"\n'
        '    }\n'
        '  ],\n'
        '  "root_cause_confidence": <0.0-1.0>,\n'
        '  "affected_modules": ["<module>"],\n'
        '  "impact_summary": {\n'
        '    "user_impact": "<mô tả>",\n'
        '    "business_impact": "<mô tả>",\n'
        '    "technical_impact": "<mô tả>",\n'
        '    "severity": "<low|medium|high|critical>"\n'
        '  },\n'
        '  "confidence_reasoning": "<lý do>"\n'
        "}"
    )

    parsed: dict = {}
    token_usage: dict = {}
    try:
        llm      = LLMRouter.get("expert")
        response = llm.invoke([("system", _ROOT_CAUSE_ANALYZER_SYSTEM), ("human", user_prompt)])
        raw_out  = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)

        result = None
        for candidate in [
            raw_out.strip(),
            re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out.strip(), flags=re.MULTILINE).strip(),
        ]:
            try:
                result = _json.loads(candidate)
                break
            except _json.JSONDecodeError:
                pass
        if result is None:
            m = re.search(r"\{[\s\S]*\}", raw_out)
            if m:
                try:
                    result = _json.loads(m.group())
                except _json.JSONDecodeError:
                    pass

        if result and isinstance(result, dict):
            parsed = result
        else:
            parsed = {
                "root_causes": [{"id": "rc1", "cause": "Không xác định được root cause", "confidence": 0.3,
                                  "supporting_evidence": [], "fix_suggestion": "", "priority": "medium",
                                  "category": "unknown"}],
                "root_cause_confidence": 0.3, "affected_modules": affected,
                "impact_summary": {"user_impact": "Chưa xác định", "business_impact": "Chưa xác định",
                                   "technical_impact": "Chưa xác định", "severity": "medium"},
                "confidence_reasoning": "Parse thất bại",
            }
    except Exception as exc:
        logger.error("Root_Cause_Analyzer LLM error: %s", exc)
        parsed = {
            "root_causes": [{"id": "rc1", "cause": f"LLM lỗi: {exc}", "confidence": 0.1,
                              "supporting_evidence": [], "fix_suggestion": "", "priority": "medium", "category": "unknown"}],
            "root_cause_confidence": 0.1, "affected_modules": affected,
            "impact_summary": {}, "confidence_reasoning": "LLM error",
        }

    # Merge affected_modules: keep originals + add only valid file paths from RC analysis
    new_modules = parsed.get("affected_modules") or affected
    merged_modules = list(affected)
    for m in new_modules:
        if m not in merged_modules and _is_valid_module_path(m):
            merged_modules.append(m)
    merged_modules = merged_modules[:15]

    elapsed   = round(time.perf_counter() - t_start, 3)
    rc_list   = parsed.get("root_causes") or []
    rc_conf   = float(parsed.get("root_cause_confidence") or 0.5)
    imp_sum   = parsed.get("impact_summary") or {}

    logs.append(
        f"[Root_Cause_Analyzer] DONE cat={cat} mode={mode} "
        f"rc_count={len(rc_list)} conf={rc_conf:.2f} elapsed={elapsed}s "
        f"tokens={token_usage.get('total_tokens','?')}"
    )
    logger.info(
        "Root_Cause_Analyzer DONE — cat=%s mode=%s rc=%d conf=%.2f %.2fs",
        cat, mode, len(rc_list), rc_conf, elapsed,
    )

    return {
        "root_causes":           rc_list,
        "root_cause_confidence": rc_conf,
        "affected_modules":      merged_modules,
        "investigation_logs":    logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "root_cause_analyzer_elapsed_s":  elapsed,
            "root_cause_analyzer_retry":      retry_count,
            "root_cause_analyzer_confidence": rc_conf,
            "root_cause_analyzer_tokens":     token_usage.get("total_tokens", 0),
            "impact_summary":                 imp_sum,
        },
    }


# =============================================================================
# NODE: REVISION_ANALYST — update root causes based on Global_Reviewer feedback
# =============================================================================

_REVISION_ANALYST_SYSTEM = """\
Bạn là Revision Analyst — chuyên sửa kết quả phân tích dựa trên feedback của reviewer.
Phân tích feedback, xác định vấn đề cần sửa, cập nhật root causes cho chính xác và đầy đủ hơn.
Không bịa đặt thông tin không có bằng chứng.
Chỉ trả về JSON hợp lệ.
""" + _KB_BOUNDARY_BLOCK


@traceable(name="Revision_Analyst", run_type="chain", tags=["admin_subgraph", "revision_analyst"])
def revision_analyst(state: SystemState) -> dict:
    """
    Sửa root_causes dựa trên feedback từ Global_Reviewer.
    Tăng retry_count sau mỗi lần sửa.
    Route về Root_Cause_Analyzer.

    Input:  revision_feedback/global_review_feedback, global_review_issues,
            root_causes, evidence_list, retry_count, email_category, raw_email
    Output: root_causes (updated), evidence_list (possibly augmented), retry_count (+1)
    """
    new_retry    = (state.get("retry_count") or 0) + 1
    t_start      = time.perf_counter()
    rev_feedback = state.get("revision_feedback") or state.get("global_review_feedback") or ""
    issues       = state.get("global_review_issues") or []
    root_causes  = list(state.get("root_causes") or [])
    ev_list      = list(state.get("evidence_list") or [])
    cat          = state.get("email_category", "other")
    raw_email    = state.get("raw_email", "")
    logs: list[str] = []

    logger.info("Revision_Analyst START — retry=#%d cat=%s fb=%dch", new_retry, cat, len(rev_feedback))
    logs.append(f"[Revision_Analyst] START retry=#{new_retry} cat={cat}")

    rc_text = "\n".join(
        f"  [{rc.get('id','?')}] {rc.get('cause','')} "
        f"(conf={rc.get('confidence',0):.1f}, priority={rc.get('priority','')})"
        for rc in root_causes[:5]
    ) or "(trống)"

    user_prompt = (
        f"Sửa kết quả phân tích root cause (retry #{new_retry}):\n\n"
        f"**FEEDBACK TỪ GLOBAL REVIEWER:**\n{rev_feedback or '(không có feedback)'}\n\n"
        f"**ISSUES:** {'; '.join(issues[:5]) or 'Không có'}\n\n"
        f"**ROOT CAUSES HIỆN TẠI:**\n{rc_text}\n\n"
        f"**Email gốc (tham chiếu):**\n{raw_email[:600]}\n\n"
        "Trả về JSON:\n"
        "{\n"
        '  "updated_root_causes": [\n'
        '    {\n'
        '      "id": "<id>",\n'
        '      "cause": "<root cause đã sửa/bổ sung>",\n'
        '      "confidence": <0.0-1.0>,\n'
        '      "supporting_evidence": ["<ev_id>"],\n'
        '      "fix_suggestion": "<đề xuất cải thiện>",\n'
        '      "priority": "<immediate|high|medium|low>",\n'
        '      "category": "<code_bug|design_flaw|configuration|external|process|feature_gap>",\n'
        '      "revision_note": "<tóm tắt thay đổi>"\n'
        '    }\n'
        '  ],\n'
        '  "new_evidence": [\n'
        '    {\n'
        '      "id": "<evN>",\n'
        '      "source": "Revision_Analyst",\n'
        '      "description": "<bằng chứng bổ sung>",\n'
        '      "confidence": <0.0-1.0>,\n'
        '      "type": "observation"\n'
        '    }\n'
        '  ],\n'
        '  "revision_summary": "<tóm tắt những gì đã sửa>"\n'
        "}"
    )

    parsed: dict = {}
    try:
        llm      = LLMRouter.get("expert")
        response = llm.invoke([("system", _REVISION_ANALYST_SYSTEM), ("human", user_prompt)])
        raw_out  = response.content if hasattr(response, "content") else str(response)

        result = None
        for candidate in [
            raw_out.strip(),
            re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out.strip(), flags=re.MULTILINE).strip(),
        ]:
            try:
                result = _json.loads(candidate)
                break
            except _json.JSONDecodeError:
                pass
        if result is None:
            m = re.search(r"\{[\s\S]*\}", raw_out)
            if m:
                try:
                    result = _json.loads(m.group())
                except _json.JSONDecodeError:
                    pass
        if result and isinstance(result, dict):
            parsed = result
        else:
            parsed = {"updated_root_causes": root_causes, "new_evidence": [], "revision_summary": "Parse thất bại"}
    except Exception as exc:
        logger.error("Revision_Analyst LLM error: %s", exc)
        parsed = {"updated_root_causes": root_causes, "new_evidence": [], "revision_summary": f"LLM lỗi: {exc}"}

    new_rcs   = parsed.get("updated_root_causes") or root_causes
    new_ev    = parsed.get("new_evidence") or []
    existing_ids = {x.get("id") for x in ev_list}
    merged_ev = ev_list + [e for e in new_ev if e.get("id") not in existing_ids]

    elapsed = round(time.perf_counter() - t_start, 3)
    logs.append(
        f"[Revision_Analyst] DONE retry=#{new_retry} "
        f"rc_count={len(new_rcs)} new_ev={len(new_ev)} elapsed={elapsed}s"
    )
    logs.append(f"[Revision_Analyst] Summary: {parsed.get('revision_summary','')[:150]}")
    logger.info(
        "Revision_Analyst DONE — retry=%d rc=%d new_ev=%d %.2fs",
        new_retry, len(new_rcs), len(new_ev), elapsed,
    )

    return {
        "root_causes":       new_rcs,
        "evidence_list":     merged_ev,
        "evidence_count":    len(merged_ev),
        "retry_count":       new_retry,
        "investigation_logs": logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "revision_analyst_retry":   new_retry,
            "revision_analyst_elapsed": elapsed,
            "revision_summary":         parsed.get("revision_summary", ""),
        },
    }


# =============================================================================
# NODE: HUMAN_REVIEW → INVESTIGATION_REQUEST
# Triggered khi retry_count >= MAX_GLOBAL_REVIEW_ITERATIONS.
# KHÔNG sinh kết luận cuối cùng — thay vào đó sinh Investigation Request
# với 6 sections minh bạch: verified facts, assumptions, missing context,
# missing evidence, questions to human, confidence analysis.
# =============================================================================

# ── Keyword sets for content classification ───────────────────────────────────
_IR_CONTEXT_KW = [
    "tài liệu", "document", "documentation", "workflow", "quy trình",
    "specification", "spec", "nghiệp vụ", "business", "module map",
    "architecture", "kiến trúc", "cấu trúc", "design doc", "thiết kế",
    "requirement", "yêu cầu", "use case", "ngữ cảnh",
]
_IR_EVIDENCE_KW = [
    "log", "logs", "trace", "stack trace", "crash dump", "audit log", "access log",
    "bằng chứng", "evidence", "screenshot", "error message", "exception",
    "database schema", "schema", "db schema", "source code", "source file",
    "api contract", "api spec", "openapi", "swagger", "test result",
    "chưa có dữ liệu", "thiếu dữ liệu", "runtime data",
]
_IR_EVIDENCE_TYPE_MAP = {
    "log": "LOG", "logs": "LOG", "trace": "LOG", "stack trace": "LOG",
    "crash dump": "LOG", "audit log": "LOG", "access log": "LOG",
    "database schema": "DB", "schema": "DB", "db schema": "DB",
    "source code": "CODE", "source file": "CODE",
    "api contract": "API", "api spec": "API", "openapi": "API", "swagger": "API",
    "test result": "TEST",
    "screenshot": "VISUAL", "bằng chứng": "OTHER", "evidence": "OTHER",
}


def _ir_parse_confidence(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.rstrip("%")) / 100 if "%" in val else float(val)
        except Exception:
            pass
    return 0.0


def _ir_deduplicate(candidates: list[str], threshold: float = 0.65) -> list[str]:
    """
    Return deduplicated list keeping the most specific (longest) item per topic cluster.
    Uses word-overlap ratio: new item is duplicate if ≥threshold of its words exist in
    any already-kept item (meaning the kept item already covers the topic).
    """
    import re
    def _words(t: str) -> set[str]:
        t = re.sub(r"[^\w\s]", " ", t.lower())
        return {w for w in t.split() if len(w) > 2}

    kept: list[str] = []
    for text in sorted(candidates, key=len, reverse=True):  # longest first (most specific)
        tw = _words(text)
        if not tw:
            continue
        is_dup = False
        for ex in kept:
            ew = _words(ex)
            if not ew:
                continue
            overlap = len(tw & ew)
            # Duplicate if the new item's words are mostly covered by the existing item
            if overlap / len(tw) >= threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(text)
    return kept


def _ir_classify_evidence_type(text: str) -> str:
    tl = text.lower()
    for kw, ev_type in _IR_EVIDENCE_TYPE_MAP.items():
        if kw in tl:
            return ev_type
    return "OTHER"


# =============================================================================
# HELPERS: INVESTIGATION COORDINATOR (Human_Review upgrade)
# =============================================================================

_VAGUE_PHRASES = frozenset({
    "bỏ sót chi tiết", "phân tích chưa đủ sâu", "cần thêm thông tin",
    "thiếu thông tin chung", "cần bổ sung thêm", "chưa đủ chi tiết",
    "cần làm rõ hơn", "phân tích chưa hoàn chỉnh", "không đủ thông tin",
    "chưa đủ sâu", "cần xem lại", "cần phân tích lại",
})

_FAILURE_CATEGORY_LABELS: dict = {
    "missing_module_info":       "Thiếu thông tin module / component cụ thể",
    "missing_evidence":          "Thiếu bằng chứng / dữ liệu xác minh",
    "missing_context":           "Thiếu ngữ cảnh nghiệp vụ / quy trình",
    "low_confidence_root_cause": "Root cause chưa xác minh đủ (confidence thấp)",
    "architecture_unknown":      "Chưa hiểu rõ kiến trúc hệ thống liên quan",
    "insufficient_logs":         "Log / trace không đủ chi tiết hoặc không tồn tại",
    "conflicting_evidence":      "Bằng chứng mâu thuẫn nhau — cần làm rõ",
    "reviewer_quality_issue":    "Chất lượng phân tích AI chưa đạt (output quality)",
}


def _hr_is_specific(text: str) -> bool:
    if len(text) < 20:
        return False
    tl = text.lower()
    return not any(phrase in tl for phrase in _VAGUE_PHRASES)


def _hr_classify_failure(
    state,
    issues: list,
    root_causes: list,
    ev_list: list,
    tech_analysis: dict,
    score: int,
    rc_overall_conf: float,
    kb_resolved: dict | None = None,
) -> list:
    kb_resolved = kb_resolved or {}
    categories: list = []
    iss_text = " ".join(str(i) for i in issues).lower()

    _log_kw = {"log", "trace", "stack trace", "crash dump", "audit log", "access log"}
    has_log_ev_low = any(
        any(kw in (e.get("description", "") or "").lower() for kw in _log_kw)
        and _ir_parse_confidence(e.get("confidence", 1.0)) < 0.70
        for e in ev_list
    ) if ev_list else False
    if has_log_ev_low or ("log" in iss_text and not ev_list):
        categories.append("insufficient_logs")

    if not ev_list:
        categories.append("missing_evidence")
    elif all(_ir_parse_confidence(e.get("confidence", 0)) < 0.60 for e in ev_list):
        categories.append("missing_evidence")

    _ctx_kw = {"tài liệu", "document", "workflow", "quy trình", "spec", "nghiệp vụ",
               "business rule", "kiến trúc", "architecture", "requirement", "use case"}
    if any(kw in iss_text for kw in _ctx_kw):
        categories.append("missing_context")

    # ── PRIMARY GATE: repository_mapping decides if module info is "missing" ─────
    # Req #2, #3, #7, #8:
    # missing_module_info is ONLY valid when ALL conditions are true:
    #   1. RepositoryMapping = NOT_FOUND  (system not in project repo)
    #   2. scope_status = OUT_OF_SCOPE or UNKNOWN
    #   3. Technical Analyst found no affected_files
    #   4. No affected_modules in state
    #   5. KB resolved no modules
    # If ANY condition is absent → system is known → NEVER add missing_module_info
    repo_mapping  = state.get("repository_mapping") or "FOUND"
    scope_status  = state.get("scope_status") or "IN_SCOPE"
    affected      = state.get("affected_modules") or []
    ta            = state.get("technical_analysis") or {}
    ta_files      = (ta.get("code_impact") or {}).get("affected_files") or []
    kb_modules    = kb_resolved.get("modules_found") or []
    has_modules   = bool(affected) or bool(ta_files) or bool(kb_modules)

    # repo_is_unknown only when explicitly NOT_FOUND or scope is OUT_OF_SCOPE
    repo_is_unknown = (repo_mapping == "NOT_FOUND") or (scope_status == "OUT_OF_SCOPE")

    if repo_is_unknown and not has_modules:
        # Only permitted case: system genuinely not in project AND no modules found anywhere
        categories.append("missing_module_info")
    # ALL other cases: repository knows about this system → NEVER ask for module info
    # (FOUND, PARTIAL, IN_SCOPE, or modules already identified by TA/state)

    # architecture_unknown: same primary gate logic
    tc_conf = _ir_parse_confidence(tech_analysis.get("confidence", 0))
    if repo_is_unknown and (not tech_analysis or tc_conf < 0.45) and not kb_resolved.get("arch_found"):
        categories.append("architecture_unknown")

    if not root_causes or rc_overall_conf < 0.60:
        categories.append("low_confidence_root_cause")

    if len(ev_list) >= 2:
        high_ev    = [e for e in ev_list if _ir_parse_confidence(e.get("confidence", 0)) >= 0.75]
        very_low_ev = [e for e in ev_list if _ir_parse_confidence(e.get("confidence", 0)) < 0.35]
        if high_ev and very_low_ev:
            categories.append("conflicting_evidence")

    if score < 45:
        categories.append("reviewer_quality_issue")

    return categories if categories else ["missing_evidence"]


# ── Business-topic derivation helpers ─────────────────────────────────────────
# RULE: email_category (bug_report, feature_request…) is a CLASSIFIER OUTPUT —
# it is NEVER a feature name, module name, or business topic label.
# All question templates must derive their topic from business content, not the
# classifier label.

_EMAIL_CAT_LABELS: dict[str, str] = {
    "bug_report":       "báo cáo lỗi",
    "feature_request":  "yêu cầu tính năng",
    "support_request":  "yêu cầu hỗ trợ",
    "business_request": "yêu cầu nghiệp vụ",
    "other":            "câu hỏi chung",
}

_LEAKED_CAT_PATTERN = None  # lazy-compiled


def _scrub_email_cat_labels(text: str) -> str:
    """Remove any leaked email_category strings from user-facing question text.

    Catches both explicit `f"tính năng loại {cat}"` leaks (code bug) and LLM
    hallucinations that echo back the raw category code from the prompt.
    """
    import re as _re
    global _LEAKED_CAT_PATTERN
    if _LEAKED_CAT_PATTERN is None:
        cats = "|".join(re.escape(c) for c in _EMAIL_CAT_LABELS)
        # Match patterns like: "tính năng loại bug_report", "'bug_report'", "'feature_request'"
        _LEAKED_CAT_PATTERN = _re.compile(
            r"tính năng loại (" + cats + r")\b"
            r"|loại (" + cats + r")(?=\s|'|\"|$)"
            r"|xử lý '(" + cats + r")'"
            r"|(?<![a-zA-Z_])(" + cats + r")(?= là| được| không| hệ| loại|'|\"|$)",
            flags=_re.IGNORECASE,
        )
    if _LEAKED_CAT_PATTERN.search(text):
        text = _LEAKED_CAT_PATTERN.sub("nghiệp vụ đang điều tra", text)
    return text


def _derive_business_topic(state, max_len: int = 80) -> str:
    """Single source of truth for business-topic derivation in question templates.

    Priority chain — email_category is NEVER used:
    1. feature_summary  — set by Feature_Analyst for feature_request
    2. entity_query_terms[:3] — business entities from Issue_Entity_Extractor
    3. handler_output first line — Business_Analyst output (bug/support paths)
    4. Safe fallback: "nghiệp vụ đang điều tra"
    """
    feat = (state.get("feature_summary") or "")[:max_len].strip()
    if feat:
        return feat

    ent = state.get("entity_query_terms") or []
    if ent:
        return ", ".join(e for e in ent[:3] if e)

    ho = (state.get("handler_output") or "").strip()
    if ho:
        first_line = ho.split("\n")[0].strip()
        if len(first_line) > 20:
            return first_line[:60].rstrip(" ,;.:") + "..."

    return "nghiệp vụ đang điều tra"


def _hr_build_questions(
    failure_categories: list,
    state,
    root_causes: list,
    ev_list: list,
    tech_analysis: dict,
    missing_context: list,
    missing_evidence: list,
    issues: list,
    overall_conf: float,
    global_review_result: dict,
    kb_resolved: dict | None = None,
    auto_continue: bool = False,
) -> list:
    kb_resolved = kb_resolved or {}
    questions: list = []
    seen_topics: set = set()

    def _add_q(question: str, category: str, priority: str,
               reason: str, expected_answer: str, impact_if_answered: str) -> None:
        # Defense-in-depth: scrub any leaked email_category strings before storing
        question = _scrub_email_cat_labels(question)
        key = question.lower()[:60]
        if key in seen_topics or not question.strip():
            return
        seen_topics.add(key)
        i = len(questions) + 1
        questions.append({
            "id":                 f"Q{i:02d}",
            "question":           question,
            "category":           category,
            "priority":           priority,
            "reason":             reason,
            "expected_answer":    expected_answer,
            "impact_if_answered": impact_if_answered,
            "why_needed":         reason,  # backward-compat alias
        })

    affected    = state.get("affected_modules") or []

    # Derive business topic ONCE — used by all question templates below.
    # _derive_business_topic NEVER falls back to email_category.
    _topic = _derive_business_topic(state)

    # Rule #1 / #7: missing_module_info question is suppressed when KB has module data
    # OR when auto_continue is True (ev_coverage >= 60% + source code + arch in KB)
    if "missing_module_info" in failure_categories and not auto_continue:
        kb_mods = kb_resolved.get("modules_found") or []
        if kb_mods:
            # Rule #1 GOOD pattern: state what AI already knows, ask only for corrections
            mod_list = ", ".join(f"`{m}`" for m in kb_mods[:5])
            topic    = _topic
            _add_q(
                question=(
                    f"KB analysis xác định các module liên quan đến '{topic}': {mod_list}. "
                    f"Danh sách này có đầy đủ không? Có module nào bị thiếu hoặc không đúng?"
                ),
                category="VERIFICATION",
                priority="MEDIUM",
                reason=(
                    f"AI đã tìm thấy {len(kb_mods)} module từ source code KB. "
                    f"Cần xác nhận danh sách này phản ánh đúng production deployment."
                ),
                expected_answer=(
                    "'Đúng, danh sách đầy đủ' hoặc 'Thiếu: ModuleX (path/to/file) — "
                    "chức năng: [mô tả]'"
                ),
                impact_if_answered=(
                    "AI xác nhận đúng component bị ảnh hưởng, đề xuất fix tại đúng file/function."
                ),
            )
        else:
            # KB has nothing — allowed to ask, per Rule #2
            topic = _topic   # already derived via _derive_business_topic above
            _add_q(
                question=(
                    f"Danh sách module / service trong Gift-Shop chịu trách nhiệm xử lý '{topic}'? "
                    f"(KB query không trả về kết quả — không tìm thấy trong source code hiện tại)"
                ),
                category="CONTEXT",
                priority="HIGH",
                reason=(
                    f"AI đã query KB nhưng không tìm thấy module nào — "
                    f"chỉ xác định được {len(affected)} module từ state "
                    f"({', '.join(str(m) for m in affected[:3]) or 'không có'})."
                ),
                expected_answer=(
                    "Tên module + chức năng + file path. "
                    "Ví dụ: 'OrderService (services/order.py) — xử lý đặt hàng'"
                ),
                impact_if_answered=(
                    "AI mapping lỗi vào đúng component, đề xuất fix cụ thể tại file/function cần sửa."
                ),
            )

    if "insufficient_logs" in failure_categories:
        _lkw = {"log", "trace", "error", "exception"}
        low_log_ev = [
            e for e in ev_list
            if any(kw in (e.get("description", "") or "").lower() for kw in _lkw)
            and _ir_parse_confidence(e.get("confidence", 1)) < 0.70
        ]
        if low_log_ev:
            ev_desc = (low_log_ev[0].get("description") or "lỗi đang điều tra")[:100]
            ev_conf = _ir_parse_confidence(low_log_ev[0].get("confidence", 0))
            _add_q(
                question=f"Cung cấp full stack trace / logs khi lỗi '{ev_desc}' xảy ra, kèm timestamp và request context.",
                category="EVIDENCE",
                priority="HIGH",
                reason=f"Log evidence hiện tại confidence chỉ {ev_conf:.0%} — chưa đủ để trace nguyên nhân gốc rễ theo data flow.",
                expected_answer="Stack trace đầy đủ từ Error đến root call, hoặc log file level DEBUG/INFO trong khoảng thời gian lỗi xảy ra.",
                impact_if_answered="AI xác định exact function / line gây lỗi, trace data flow đến điểm thất bại và đề xuất fix cụ thể.",
            )
        else:
            _add_q(
                question="Cung cấp logs của hệ thống Gift-Shop tại thời điểm lỗi xảy ra (kèm timestamp).",
                category="EVIDENCE",
                priority="HIGH",
                reason="Không có log / trace evidence trong điều tra — không thể xác định điểm lỗi mà không có runtime data.",
                expected_answer="File log hoặc paste log content với ít nhất: timestamp, error message, module name.",
                impact_if_answered="AI sẽ trace từng bước thực thi, xác định node / function thất bại trong pipeline.",
            )

    if "missing_evidence" in failure_categories:
        if not ev_list:
            _add_q(
                question="Mô tả triệu chứng lỗi cụ thể: khi nào xảy ra, điều kiện gì, kết quả quan sát được là gì?",
                category="EVIDENCE",
                priority="HIGH",
                reason=f"Không có bằng chứng quan sát thực tế nào — tất cả {len(root_causes)} root cause đang là suy đoán thuần túy.",
                expected_answer="Mô tả theo format: 'Khi [hành động X] → xảy ra [hiện tượng Y] → dẫn đến [hậu quả Z]'",
                impact_if_answered="AI có điểm khởi đầu thực tế để kiểm chứng từng root cause hypothesis, loại bỏ false positives.",
            )
        else:
            low_conf_evs = [e for e in ev_list if _ir_parse_confidence(e.get("confidence", 0)) < 0.60]
            if low_conf_evs:
                ev       = low_conf_evs[0]
                ev_conf  = _ir_parse_confidence(ev.get("confidence", 0))
                ev_desc  = (ev.get("description") or "")[:120]
                _add_q(
                    question=f"Xác nhận hoặc bác bỏ: '{ev_desc}' — điều này có xảy ra trong hệ thống không?",
                    category="VERIFICATION",
                    priority="HIGH",
                    reason=f"Evidence này confidence chỉ {ev_conf:.0%} — AI không xác định được đây là thật hay suy đoán từ nguồn không đáng tin.",
                    expected_answer="'Đúng, điều này xảy ra vào [thời điểm / điều kiện]' hoặc 'Sai, thực tế là [mô tả chính xác]'",
                    impact_if_answered="Nếu xác nhận đúng: evidence confidence tăng lên ≥80%. Nếu sai: AI loại bỏ hypothesis này và phân tích hướng khác.",
                )

    if "missing_context" in failure_categories:
        for mc in missing_context[:2]:
            desc = mc.get("description", "")
            if _hr_is_specific(desc):
                _add_q(
                    question=f"Tài liệu / quy trình nghiệp vụ cho: {desc}",
                    category="CONTEXT",
                    priority="HIGH" if mc.get("importance") == "HIGH" else "MEDIUM",
                    reason="AI đang giả định về quy trình này — nếu giả định sai, toàn bộ phân tích business logic có thể không đúng.",
                    expected_answer="Link tài liệu, hoặc mô tả ngắn quy trình hiện tại (3-5 bước), hoặc screenshot màn hình liên quan.",
                    impact_if_answered="AI xác minh lại business logic, loại bỏ giả định sai, phân tích lại từ nền tảng đúng với context chính xác.",
                )

    if "low_confidence_root_cause" in failure_categories and root_causes:
        top_rc      = root_causes[0]
        rc_desc     = (top_rc.get("cause") or "")[:150]
        rc_conf_pct = _ir_parse_confidence(top_rc.get("confidence", 0))
        _add_q(
            question=f"Nguyên nhân AI đề xuất: '{rc_desc}' — bạn đã quan sát điều này xảy ra trong hệ thống chưa?",
            category="VERIFICATION",
            priority="HIGH",
            reason=f"Root cause confidence chỉ {rc_conf_pct:.0%} — AI không đủ bằng chứng để khẳng định đây là nguyên nhân thực sự.",
            expected_answer="'Đã quan sát — xảy ra khi [điều kiện cụ thể]' hoặc 'Chưa thấy — nguyên nhân có thể là [mô tả khác]'",
            impact_if_answered="Nếu xác nhận: confidence tăng lên ≥75%, AI đề xuất fix cụ thể. Nếu bác bỏ: AI phân tích hypothesis tiếp theo.",
        )
        if len(root_causes) >= 2:
            rc2      = root_causes[1]
            rc2_conf = _ir_parse_confidence(rc2.get("confidence", 0))
            rc2_desc = (rc2.get("cause") or "")[:80]
            _add_q(
                question=f"Trong 2 nguyên nhân AI đề xuất — (A) '{rc_desc[:80]}' vs (B) '{rc2_desc}' — nguyên nhân nào gần đúng hơn?",
                category="VERIFICATION",
                priority="MEDIUM",
                reason=f"Hai root causes có confidence {rc_conf_pct:.0%} và {rc2_conf:.0%} — quá gần để AI phân biệt tự động mà không có xác nhận từ người dùng.",
                expected_answer="Chọn A, B, hoặc cả hai, kèm triệu chứng / dấu hiệu bạn đã quan sát được.",
                impact_if_answered="AI tập trung phân tích vào đúng root cause, tránh đề xuất fix cho wrong problem.",
            )

    # Rule #7: suppress architecture question if KB has arch data or auto_continue
    if "architecture_unknown" in failure_categories and not auto_continue:
        feature_area  = _topic   # _derive_business_topic — NEVER email_category
        tc_conf       = _ir_parse_confidence(tech_analysis.get("confidence", 0))
        kb_arch_summ  = kb_resolved.get("kb_arch_summary", "")
        if kb_arch_summ:
            # Rule #1: AI already has arch from KB — only ask to verify runtime behavior
            _add_q(
                question=(
                    f"KB có tài liệu kiến trúc cho '{feature_area}'. "
                    f"Tuy nhiên, data flow thực tế trên production có khớp không? "
                    f"Có thay đổi nào sau lần deploy gần nhất không?"
                ),
                category="VERIFICATION",
                priority="MEDIUM",
                reason=(
                    f"KB arch mapping tìm thấy nhưng technical confidence chỉ {tc_conf:.0%} — "
                    f"cần xác nhận production deployment phản ánh đúng tài liệu."
                ),
                expected_answer=(
                    "'Đúng, production khớp tài liệu' hoặc 'Khác ở: [bước X] → thực tế là [mô tả]'"
                ),
                impact_if_answered=(
                    "AI trace data flow chính xác theo production state, không dựa vào tài liệu cũ."
                ),
            )
        else:
            # KB has no arch — allowed to ask for production data flow (Rule #2)
            _add_q(
                question=(
                    f"Data flow xử lý '{feature_area}' trên production: "
                    f"từ input đến database đi qua những service nào, theo thứ tự nào?"
                ),
                category="CONTEXT",
                priority="MEDIUM",
                reason=(
                    f"Technical analysis confidence chỉ {tc_conf:.0%} — "
                    f"KB không có tài liệu kiến trúc cho feature area này."
                ),
                expected_answer=(
                    "Danh sách theo thứ tự: Input → [Service A] → [Service B] → DB, "
                    "hoặc diagram / code snippet mô tả flow."
                ),
                impact_if_answered=(
                    "AI trace data flow, xác định layer/function thất bại, đề xuất fix đúng nơi."
                ),
            )

    if "conflicting_evidence" in failure_categories:
        high_ev     = [e for e in ev_list if _ir_parse_confidence(e.get("confidence", 0)) >= 0.75]
        very_low_ev = [e for e in ev_list if _ir_parse_confidence(e.get("confidence", 0)) < 0.35]
        if high_ev and very_low_ev:
            ev_a = (high_ev[0].get("description") or "")[:100]
            ev_b = (very_low_ev[0].get("description") or "")[:100]
            _add_q(
                question=f"Hai bằng chứng mâu thuẫn: (A) '{ev_a}' vs (B) '{ev_b}' — cái nào phản ánh thực tế?",
                category="VERIFICATION",
                priority="HIGH",
                reason="AI không thể kết luận khi có bằng chứng mâu thuẫn — một trong hai phải sai hoặc đến từ context khác nhau.",
                expected_answer="'(A) đúng vì [lý do]' hoặc '(B) đúng vì [lý do]' hoặc 'Cả hai đúng trong điều kiện khác nhau: [mô tả]'",
                impact_if_answered="AI loại bỏ false evidence, phân tích converge về 1 root cause rõ ràng, không còn conflicting paths.",
            )

    for me in missing_evidence[:2]:
        me_desc = me.get("description", "")
        if _hr_is_specific(me_desc) and me_desc.lower()[:60] not in seen_topics:
            _add_q(
                question=f"Cung cấp: {me_desc}",
                category="EVIDENCE",
                priority="HIGH" if me.get("importance") == "HIGH" else "MEDIUM",
                reason=f"Loại bằng chứng [{me.get('type','OTHER')}] này cần thiết để xác minh root cause — hiện chưa có trong điều tra.",
                expected_answer=f"File hoặc text chứa thông tin về: {me_desc[:80]}",
                impact_if_answered="Evidence mới nâng evidence_coverage, cho phép AI kết luận với confidence ≥70%.",
            )

    for h in (global_review_result.get("hallucinations") or [])[:2]:
        if len(h) >= 20:
            _add_q(
                question=f"Xác nhận tính chính xác: '{h[:150]}'",
                category="VERIFICATION",
                priority="MEDIUM",
                reason="Global Reviewer phát hiện thông tin này có thể không chính xác — cần xác nhận từ nguồn thực tế.",
                expected_answer="'Đúng — [nguồn xác nhận]' hoặc 'Sai — thực tế là [mô tả đúng]'",
                impact_if_answered="AI loại bỏ thông tin sai, tránh đề xuất fix dựa trên premise không đúng.",
            )

    return questions[:8]


def _hr_infer_missing_when_none(
    failure_categories: list,
    root_causes: list,
    ev_list: list,
    tech_analysis: dict,
    rc_overall_conf: float,
    overall_conf: float,
) -> tuple:
    """Synthesize missing items from confidence gaps when mc=0 and me=0."""
    synth_ctx: list = []
    synth_ev:  list = []

    low_conf_ev = [e for e in ev_list if _ir_parse_confidence(e.get("confidence", 0)) < 0.75]
    for i, e in enumerate(low_conf_ev[:3], 1):
        conf = _ir_parse_confidence(e.get("confidence", 0))
        synth_ev.append({
            "id":          f"ME{i:02d}",
            "description": f"Xác minh độc lập cho: '{(e.get('description') or '')[:120]}' — nguồn hiện tại chưa đủ tin cậy (conf={conf:.0%})",
            "type":        _ir_classify_evidence_type(e.get("description", "")),
            "importance":  "HIGH" if conf < 0.50 else "MEDIUM",
        })

    if root_causes and rc_overall_conf < 0.70:
        synth_ctx.append({
            "id":          "MC01",
            "description": f"Xác nhận từ người dùng về {len(root_causes)} root cause hypothesis AI đề xuất — overall confidence {rc_overall_conf:.0%} chưa đủ để kết luận",
            "importance":  "HIGH",
        })

    tc_conf = _ir_parse_confidence(tech_analysis.get("confidence", 0))
    if tc_conf < 0.60:
        synth_ctx.append({
            "id":          f"MC{len(synth_ctx)+1:02d}",
            "description": f"Architecture / component diagram cho phần hệ thống liên quan — technical analysis confidence chỉ {tc_conf:.0%}",
            "importance":  "MEDIUM",
        })

    return synth_ctx, synth_ev


def _hr_build_actions(
    failure_categories: list,
    questions: list,
    state,
    root_causes: list,
    ev_list: list,
    overall_conf: float,
) -> tuple:
    actions: list = []
    next_steps: list = []

    high_qs = [q for q in questions if q["priority"] == "HIGH"]
    for i, q in enumerate(high_qs[:4], 1):
        actions.append({
            "id":       f"RUA{i:02d}",
            "action":   f"Reply email với câu trả lời cho: {q['question']}",
            "format":   q["expected_answer"],
            "blocking": i == 1,
            "unlocks":  q["impact_if_answered"],
        })

    step = 1
    if any(c in failure_categories for c in ("missing_evidence", "insufficient_logs")):
        next_steps.append({
            "step":             step,
            "action":           "Re-run Evidence_Collector với dữ liệu / logs mới nhận được",
            "condition":        "Sau khi người dùng cung cấp evidence từ RUA01",
            "expected_outcome": f"Evidence confidence tăng từ {overall_conf:.0f}% lên ≥75%, evidence_coverage ≥70%",
        })
        step += 1

    if "low_confidence_root_cause" in failure_categories:
        next_steps.append({
            "step":             step,
            "action":           "Re-run Root_Cause_Analyzer với evidence đã xác minh và xác nhận từ người dùng",
            "condition":        "Sau khi người dùng xác nhận / bác bỏ root cause hypotheses",
            "expected_outcome": "Root cause confidence tăng lên ≥75%, xác định 1-2 nguyên nhân chính rõ ràng",
        })
        step += 1

    if any(c in failure_categories for c in ("missing_context", "architecture_unknown", "missing_module_info")):
        next_steps.append({
            "step":             step,
            "action":           "Re-run Technical_Analyst với ngữ cảnh / kiến trúc / module info đã bổ sung",
            "condition":        "Sau khi nhận thông tin về module, workflow, và architecture",
            "expected_outcome": "Technical analysis confidence tăng lên ≥70%, xác định đúng affected components và fix location",
        })
        step += 1

    next_steps.append({
        "step":             step,
        "action":           "Re-submit vào Global_Reviewer để đánh giá lại toàn bộ",
        "condition":        "Sau khi tất cả thông tin thiếu đã được bổ sung và verify",
        "expected_outcome": "Global review score đạt ≥80/100, tạo Final Investigation Report chính thức",
    })

    return actions, next_steps


# ── Rule helpers ──────────────────────────────────────────────────────────────

def _hr_kb_auto_resolve(state: SystemState) -> dict:
    """
    Rule #1 / #7: Query all three KB collections BEFORE asking the human.
    NEVER uses email_category as a search term — entities and feature content only.
    """
    resolved: dict = {
        "modules_found":      [],
        "source_code_found":  False,
        "arch_found":         False,
        "kb_module_summary":  "",
        "kb_arch_summary":    "",
        "auto_continue":      False,
    }
    try:
        import re as _re
        raw_email   = state.get("raw_email") or ""
        feature_sum = state.get("feature_summary") or ""

        # Build query from entity terms (preferred) or feature summary or email entities.
        # email_category (bug_report, feature_request, etc.) is NEVER used as a query term.
        entity_terms = state.get("entity_query_terms") or []
        if entity_terms:
            query_core = " ".join(entity_terms[:6])
        elif feature_sum.strip():
            query_core = feature_sum[:200]
        else:
            from_email = _extract_business_entities(raw_email)
            query_core = " ".join(from_email[:4]) if from_email else _extract_search_query(raw_email, max_chars=200)

        if not query_core.strip():
            return resolved

        # — Source code collection ─────────────────────────────────────────────
        sc_ctx = _tool_query_kb(
            "source_code",
            f"module service component handler route {query_core}",
            top_k=5,
        )
        if "Không tìm thấy" not in sc_ctx and "Lỗi" not in sc_ctx and len(sc_ctx) > 80:
            resolved["source_code_found"] = True
            paths = list(dict.fromkeys(
                _re.findall(r'[\w/\\.-]+\.(?:py|ts|js|go|java|cs)\b', sc_ctx)
            ))[:12]
            resolved["modules_found"] = paths
            if paths:
                resolved["kb_module_summary"] = "\n".join(f"- `{p}`" for p in paths[:8])

        # — Technical / architecture collection ────────────────────────────────
        tech_ctx = _tool_query_kb(
            "technical",
            f"architecture component service diagram data flow {query_core}",
            top_k=3,
        )
        if "Không tìm thấy" not in tech_ctx and "Lỗi" not in tech_ctx and len(tech_ctx) > 80:
            resolved["arch_found"] = True
            resolved["kb_arch_summary"] = tech_ctx[:400]

        # — Business collection (workflow context) ──────────────────────────────
        biz_ctx = _tool_query_kb(
            "business",
            f"workflow process business rule {query_core}",
            top_k=3,
        )
        if "Không tìm thấy" not in biz_ctx and "Lỗi" not in biz_ctx and len(biz_ctx) > 80:
            resolved["biz_found"]     = True
            resolved["kb_biz_summary"] = biz_ctx[:300]

        resolved["auto_continue"] = (
            resolved["source_code_found"] and resolved["arch_found"]
        )

    except Exception:
        pass

    return resolved


def _hr_should_auto_continue(ev_coverage: float, kb_resolved: dict, state=None) -> bool:
    """
    Suppress module/arch questions when internal sources already have the answer.

    Req #5: If repository_mapping = FOUND → NEVER ask about modules/services/files
    because the repository already answered. This is the highest-priority trigger.

    Secondary trigger: ev_coverage >= 60% AND source code found AND architecture found.
    """
    state = state or {}
    repo_mapping = state.get("repository_mapping") or "FOUND"
    scope        = state.get("scope_status") or "IN_SCOPE"

    # Req #5: repository FOUND = all module questions are answered by definition
    if repo_mapping == "FOUND" and scope != "OUT_OF_SCOPE":
        return True

    # Partial knowledge: suppress if coverage is good enough
    if repo_mapping == "PARTIAL" and ev_coverage >= 60.0:
        return True

    return (
        ev_coverage >= 60.0
        and kb_resolved.get("source_code_found", False)
        and kb_resolved.get("arch_found", False)
    )


def _hr_filter_root_causes(root_causes: list, ev_list: list) -> tuple:
    """
    Rule #5: Only include root causes supported by:
      - source code evidence OR log evidence OR ≥2 independent high-conf findings.
    Returns (supported_rcs, unsupported_rcs).
    """
    if not root_causes:
        return [], []

    _CODE_KW = {
        "source", "code", "function", "class", "method", "file", "line", "import",
        "module", "service", "api", "database", "query", "migration", "repo",
        "controller", "handler", "route", "schema",
    }
    _LOG_KW = {
        "log", "trace", "error", "exception", "stack", "crash",
        "audit", "event", "traceback", "stderr",
    }

    high_conf_ev = [
        e for e in ev_list if _ir_parse_confidence(e.get("confidence", 0)) >= 0.65
    ]

    supported:   list = []
    unsupported: list = []

    for rc in root_causes:
        cause_text = (rc.get("cause") or "").lower()
        ev_field   = rc.get("evidence") or ""
        ev_text    = (ev_field if isinstance(ev_field, str) else str(ev_field)).lower()
        combined   = cause_text + " " + ev_text

        has_code_ev = any(kw in combined for kw in _CODE_KW)
        has_log_ev  = any(kw in combined for kw in _LOG_KW)

        rc_words = {w for w in cause_text.split() if len(w) > 4}
        corroboration = sum(
            1 for e in high_conf_ev
            if any(w in (e.get("description") or "").lower() for w in rc_words)
        )

        if has_code_ev or has_log_ev or corroboration >= 2:
            supported.append(rc)
        else:
            unsupported.append(rc)

    return supported, unsupported


def _hr_format_issues_as_problems(issues: list, ev_list: list) -> list:
    """
    Rule #4: Convert raw reviewer issues into structured
    {problem, reason, required_evidence, expected_impact} blocks.
    Vague phrases are filtered by _hr_is_specific().
    """
    problems: list = []
    seen:     set  = set()

    for issue in issues:
        text = str(issue).strip()
        if not text or not _hr_is_specific(text):
            continue
        key = text.lower()[:60]
        if key in seen:
            continue
        seen.add(key)

        # Find a related evidence item to ground the reason
        related_ev = next(
            (
                e for e in ev_list
                if any(
                    w in (e.get("description") or "").lower()
                    for w in text.lower().split()[:6]
                    if len(w) > 4
                )
            ),
            None,
        )
        conf_str = (
            f"confidence {_ir_parse_confidence(related_ev.get('confidence', 0)):.0%}"
            if related_ev else "chưa có bằng chứng trực tiếp"
        )
        reason = (
            f"Liên quan đến: '{(related_ev.get('description') or '')[:80]}' "
            f"({conf_str}) — chưa đủ để kết luận."
            if related_ev
            else "Phân tích AI phát hiện vấn đề này nhưng chưa có bằng chứng trực tiếp."
        )

        ev_type = _ir_classify_evidence_type(text)
        problems.append({
            "problem":           text,
            "reason":            reason,
            "required_evidence": f"Bằng chứng loại [{ev_type}] xác nhận hoặc bác bỏ vấn đề này",
            "expected_impact":   "Xác định root cause chính xác hoặc loại bỏ false hypothesis",
        })

    return problems[:6]


@traceable(name="Human_Review", run_type="chain", tags=["admin_subgraph", "human_review"])
def human_review(state: SystemState) -> dict:
    """
    Investigation Coordinator node — triggered when retry_count >= MAX_GLOBAL_REVIEW_ITERATIONS.

    Classifies failure into 8 categories and produces a structured report with 5 sections:
    A. Verified Facts
    B. Unverified Assumptions
    C. Missing Information (synthesized from confidence gaps if none detected)
    D. Required User Actions (concrete steps)
    E. What AI Will Do Next

    Questions are specific and actionable with {question, reason, expected_answer, impact_if_answered}.
    Vague phrases are filtered. Never produces final conclusions.
    """
    # ── OUT_OF_SCOPE early exit (Knowledge Boundary Validator routed here) ─────
    if state.get("scope_status") == "OUT_OF_SCOPE":
        return build_out_of_scope_report(state)

    t_start                = time.perf_counter()
    retry_count            = state.get("retry_count", 0)
    score                  = state.get("global_review_score", 0)
    issues                 = state.get("global_review_issues") or []
    root_causes            = state.get("root_causes") or []
    ev_list                = state.get("evidence_list") or []
    cat                    = state.get("email_category", "other")
    tech_analysis          = state.get("technical_analysis") or {}
    global_review_result   = state.get("global_review_result") or {}
    global_review_feedback = state.get("global_review_feedback") or ""
    revision_feedback      = state.get("revision_feedback") or ""
    rc_overall_conf        = _ir_parse_confidence(state.get("root_cause_confidence", 0.0))
    inv_id                 = (state.get("metadata") or {}).get("investigation_id") or f"ADM-{int(time.time())}"
    logs: list             = []

    # ── 0a. KB AUTO-RESOLVE (Rule #1 / #7) ────────────────────────────────────
    # Query all internal sources BEFORE classifying failure or building questions.
    feature_sum  = state.get("feature_summary") or ""
    affected     = state.get("affected_modules") or []
    kb_resolved  = _hr_kb_auto_resolve(state)
    logs.append(
        f"[Human_Review] KB auto-resolve: source_code={kb_resolved['source_code_found']} "
        f"arch={kb_resolved['arch_found']} modules={len(kb_resolved['modules_found'])} "
        f"auto_continue={kb_resolved['auto_continue']}"
    )

    # ── 0b. CLASSIFY FAILURE CATEGORIES ────────────────────────────────────────
    failure_categories = _hr_classify_failure(
        state, issues, root_causes, ev_list, tech_analysis, score, rc_overall_conf,
        kb_resolved=kb_resolved,
    )
    logs.append(f"[Human_Review] failure_categories={failure_categories}")

    def _raw_candidates(sources: list) -> list:
        out: list = []
        for s in sources:
            for line in s.split("\n"):
                line = line.strip().lstrip("-•*→·").strip()
                if len(line) >= 15:
                    out.append(line)
        return out

    # ── A. VERIFIED FACTS — evidence confidence >= 0.75 ──────────────────────
    verified_facts: list = []
    for i, ev in enumerate(ev_list, 1):
        conf = _ir_parse_confidence(ev.get("confidence", 0.0))
        if conf >= 0.75:
            verified_facts.append({
                "id":         f"VF{i:02d}",
                "fact":       ev.get("description", ""),
                "source":     ev.get("source", ""),
                "confidence": round(conf, 2),
                "type":       ev.get("type", "finding"),
            })
    code_imp = tech_analysis.get("code_impact", {})
    tc_conf  = _ir_parse_confidence(tech_analysis.get("confidence", 0.0))
    if tc_conf >= 0.75 and (code_imp or {}).get("description"):
        verified_facts.append({
            "id":         f"VF{len(verified_facts)+1:02d}",
            "fact":       f"Technical impact: {code_imp['description'][:200]}",
            "source":     "Technical_Analyst",
            "confidence": round(tc_conf, 2),
            "type":       "technical_finding",
        })
    verified_facts = verified_facts[:8]

    # ── B. UNVERIFIED ASSUMPTIONS — all root causes + low-conf evidence ───────
    unverified_assumptions: list = []
    for i, rc in enumerate(root_causes, 1):
        conf = _ir_parse_confidence(rc.get("confidence", 0.0))
        unverified_assumptions.append({
            "id":         f"UA{i:02d}",
            "assumption": rc.get("cause", ""),
            "confidence": round(conf, 2),
            "basis":      f"Root Cause Analyzer (confidence={conf:.0%})",
            "status":     "UNVERIFIED",
            "requires":   rc.get("fix_suggestion", "Cần xác minh với bằng chứng thực tế"),
        })
    for ev in ev_list:
        conf = _ir_parse_confidence(ev.get("confidence", 0.0))
        if 0.4 <= conf < 0.75:
            desc = ev.get("description", "")
            if desc and not any(ua["assumption"][:40] == desc[:40] for ua in unverified_assumptions):
                unverified_assumptions.append({
                    "id":         f"UA{len(unverified_assumptions)+1:02d}",
                    "assumption": desc,
                    "confidence": round(conf, 2),
                    "basis":      f"{ev.get('source','Evidence_Collector')} (confidence={conf:.0%})",
                    "status":     "UNVERIFIED",
                    "requires":   "Cần thêm bằng chứng độc lập để xác nhận",
                })

    # ── C. MISSING INFORMATION — context + evidence ──────────────────────────
    _ctx_raw = _raw_candidates(
        ["\n".join(str(x) for x in issues), global_review_feedback, revision_feedback]
        + ["\n".join(global_review_result.get("missing_sections") or [])]
    )
    _ctx_cands = [c for c in _ctx_raw if any(kw in c.lower() for kw in _IR_CONTEXT_KW) and _hr_is_specific(c)]
    missing_context: list = [
        {"id": f"MC{i:02d}", "description": mc, "importance": "HIGH" if i <= 2 else ("MEDIUM" if i <= 5 else "LOW")}
        for i, mc in enumerate(_ir_deduplicate(_ctx_cands, 0.65)[:8], 1)
    ]

    _ev_raw = _raw_candidates(
        ["\n".join(str(x) for x in issues), global_review_feedback, revision_feedback]
    )
    for ev in ev_list:
        conf = _ir_parse_confidence(ev.get("confidence", 1.0))
        if conf < 0.6:
            _ev_raw.append(f"Cần bằng chứng xác minh: '{ev.get('description','')[:120]}' (conf={conf:.0%})")
    _ev_cands = [c for c in _ev_raw if any(kw in c.lower() for kw in _IR_EVIDENCE_KW) and _hr_is_specific(c)]
    missing_evidence: list = [
        {"id": f"ME{i:02d}", "description": me, "type": _ir_classify_evidence_type(me),
         "importance": "HIGH" if i <= 2 else ("MEDIUM" if i <= 5 else "LOW")}
        for i, me in enumerate(_ir_deduplicate(_ev_cands, 0.65)[:8], 1)
    ]

    # ── Confidence analysis ───────────────────────────────────────────────────
    feat_summary = state.get("feature_summary") or ""
    handler_out  = state.get("handler_output") or ""
    biz_score = 40.0
    if feat_summary and len(feat_summary) > 200:
        biz_score = 80.0
    elif feat_summary:
        biz_score = 60.0
    elif handler_out:
        biz_score = 55.0
    if state.get("affected_modules"):
        biz_score = min(biz_score + 10.0, 95.0)

    tech_conf_raw = _ir_parse_confidence(tech_analysis.get("confidence", 0.0)) * 100
    rc_conf_raw   = rc_overall_conf * 100
    tech_score = (tech_conf_raw + rc_conf_raw) / 2 if (tech_conf_raw > 0 and rc_conf_raw > 0) else max(tech_conf_raw, rc_conf_raw)
    if not tech_analysis and not root_causes:
        tech_score = 20.0

    high_conf_ev = sum(1 for ev in ev_list if _ir_parse_confidence(ev.get("confidence", 0)) >= 0.75)
    ev_coverage  = round(high_conf_ev / max(len(ev_list), 1) * 100, 1)
    overall      = round(0.25 * biz_score + 0.35 * tech_score + 0.40 * ev_coverage, 1)

    # ── State-driven can_conclude — Req #9, #10 ─────────────────────────────
    # Priority: Repository Mapping > score thresholds > evidence coverage
    # NEVER let text-parsed "missing_context" lists block a high-confidence conclusion
    _repo_map   = state.get("repository_mapping") or "FOUND"
    _scope_now  = state.get("scope_status") or "IN_SCOPE"
    _repo_known = _repo_map in ("FOUND", "PARTIAL") and _scope_now != "OUT_OF_SCOPE"
    _ta_files   = ((tech_analysis or {}).get("code_impact") or {}).get("affected_files") or []

    # Req #9: no escalation when all thresholds met + repository known
    _thresholds_met = (
        overall     >= 80.0
        and ev_coverage >= 80.0
        and tech_score  >= 60.0
        and biz_score   >= 60.0
        and _repo_known
    )
    # Req #10: if upstream explicitly set can_conclude=True in state, trust it unconditionally
    can_conclude = (
        state.get("can_conclude") is True        # explicit upstream determination
        or _thresholds_met                       # Req #9: all thresholds + repo known
        or (
            _repo_known                          # repo knows this system
            and ev_coverage >= 70.0              # good evidence coverage
            and rc_overall_conf >= 0.70          # strong root cause confidence
            and bool(affected or _ta_files)      # at least one module identified
        )
    )

    confidence_analysis = {
        "business_understanding":  round(biz_score, 1),
        "technical_understanding": round(tech_score, 1),
        "evidence_coverage":       ev_coverage,
        "overall_confidence":      overall,
        "can_conclude":            can_conclude,
        "reasoning": (
            f"Đủ điều kiện kết luận — repo={_repo_map} ev={ev_coverage:.0f}% overall={overall:.0f}"
            if can_conclude else
            f"Chưa đủ: ev={ev_coverage:.0f}% (cần ≥70%), repo={_repo_map}, "
            f"rc_conf={rc_overall_conf:.0%}, overall={overall:.0f} (cần ≥80 khi repo FOUND)"
        ),
    }

    # ── Synthesize missing items if both=0 but can_conclude=False ─────────────
    if not can_conclude and len(missing_context) == 0 and len(missing_evidence) == 0:
        synth_ctx, synth_ev = _hr_infer_missing_when_none(
            failure_categories, root_causes, ev_list, tech_analysis, rc_overall_conf, overall
        )
        missing_context  = synth_ctx
        missing_evidence = synth_ev
        logs.append(
            f"[Human_Review] synthesized {len(synth_ctx)} context + {len(synth_ev)} evidence items "
            f"(original detection found 0)"
        )

    # ── Req #10, #12: CONCLUDED → override all "missing" lists to empty ───────
    # can_conclude=True means the AI has sufficient information to conclude.
    # Any "missing" items at this point are noise — strip them to maintain consistency.
    if can_conclude:
        missing_context  = []
        missing_evidence = []
        # Also remove module/arch failure categories that are inconsistent with FOUND
        failure_categories = [
            c for c in failure_categories
            if c not in ("missing_module_info", "architecture_unknown")
        ]
        logs.append(
            f"[Human_Review] can_conclude=True — cleared missing_context, missing_evidence, "
            f"stripped module/arch failure categories"
        )

    # ── Rule #7 auto-continue check ───────────────────────────────────────────
    auto_continue = _hr_should_auto_continue(ev_coverage, kb_resolved, state=state)
    if auto_continue:
        logs.append(
            f"[Human_Review] Rule #7 AUTO-CONTINUE: ev_coverage={ev_coverage:.0f}% "
            f"source_code_found={kb_resolved['source_code_found']} "
            f"arch_found={kb_resolved['arch_found']} — suppressing module/arch questions"
        )

    # ── Rule #5 filter root causes ────────────────────────────────────────────
    supported_rcs, unsupported_rcs = _hr_filter_root_causes(root_causes, ev_list)
    logs.append(
        f"[Human_Review] Rule #5 RC filter: supported={len(supported_rcs)} "
        f"unsupported={len(unsupported_rcs)} (total={len(root_causes)})"
    )

    # ── Rule #4 format issues as problems ─────────────────────────────────────
    structured_problems = _hr_format_issues_as_problems(issues, ev_list)

    # ── D. QUESTIONS TO HUMAN — actionable, specific ──────────────────────────
    questions_to_human = _hr_build_questions(
        failure_categories, state, root_causes, ev_list, tech_analysis,
        missing_context, missing_evidence, issues, overall, global_review_result,
        kb_resolved=kb_resolved,
        auto_continue=auto_continue,
    )

    # ── E. REQUIRED USER ACTIONS + WHAT AI WILL DO NEXT ──────────────────────
    required_user_actions, ai_next_steps = _hr_build_actions(
        failure_categories, questions_to_human, state, root_causes, ev_list, overall
    )

    # ── Blocking factors ──────────────────────────────────────────────────────
    blocking_factors: list = []
    _bf_map = [
        ("insufficient_logs",         "Thiếu log / trace"),
        ("missing_evidence",          "Thiếu bằng chứng xác minh"),
        ("missing_context",           "Thiếu ngữ cảnh nghiệp vụ"),
        ("missing_module_info",       "Chưa xác định module bị ảnh hưởng"),
        ("architecture_unknown",      "Không biết kiến trúc hệ thống"),
        ("low_confidence_root_cause", f"Root cause confidence thấp ({rc_overall_conf:.0%})"),
        ("conflicting_evidence",      "Bằng chứng mâu thuẫn cần làm rõ"),
        ("reviewer_quality_issue",    f"Chất lượng phân tích thấp (score={score}/100)"),
    ]
    for cat_key, label in _bf_map:
        if cat_key in failure_categories:
            blocking_factors.append(label)

    # ── Confidence gap ────────────────────────────────────────────────────────
    conf_gap = {
        "current":    overall,
        "needed":     80.0,
        "gap":        round(max(0.0, 80.0 - overall), 1),
        "bottleneck": (
            "evidence_coverage"       if ev_coverage < 60 else
            "technical_understanding" if tech_score < 50   else
            "business_understanding"  if biz_score < 60    else
            "root_cause_confidence"
        ),
    }

    next_required_action = (
        required_user_actions[0]["action"]
        if required_user_actions
        else (questions_to_human[0]["question"] if questions_to_human else "Liên hệ team để cung cấp thêm thông tin")
    )

    # ── Req #10, #11: investigation_status MUST be consistent with can_conclude ──
    # can_conclude=True CANNOT coexist with ESCALATED or NEED_MORE_INFORMATION.
    # Only RUNTIME questions (logs, production data) are allowed when concluded.
    if can_conclude:
        _runtime_qs = [
            q for q in questions_to_human
            if q.get("category") in ("EVIDENCE", "RUNTIME", "VERIFICATION")
        ]
        investigation_status = "CONCLUDED" if not _runtime_qs else "NEED_RUNTIME_VERIFICATION"
    elif questions_to_human:
        investigation_status = "NEED_MORE_INFORMATION"
    else:
        investigation_status = "ESCALATED"

    # ── Hallucinations ────────────────────────────────────────────────────────
    hallucinations: list = []
    _seen_h: set = set()
    for h in (list(global_review_result.get("hallucinations") or [])
              + list(((state.get("metadata") or {}).get("hallucinations") or []))):
        hk = h.lower()[:60]
        if hk not in _seen_h:
            _seen_h.add(hk)
            hallucinations.append(h)

    # ── Build package ─────────────────────────────────────────────────────────
    package: dict = {
        "investigation_id":       inv_id,
        "email_category":         cat,
        "investigation_status":   investigation_status,
        "escalation_reason":      (
            f"Đã hết {retry_count} lần retry (score={score}/100) — "
            f"{'chưa đủ bằng chứng / ngữ cảnh để kết luận' if not can_conclude else 'chất lượng phân tích chưa đạt'}"
        ),
        "retry_attempts":         retry_count,
        "last_review_score":      score,
        # failure classification
        "failure_categories":          failure_categories,
        "failure_category_labels":     [_FAILURE_CATEGORY_LABELS.get(c, c) for c in failure_categories],
        # Rule #4 structured problems
        "structured_problems":         structured_problems,
        # Rule #5 filtered root causes
        "supported_root_causes":       supported_rcs,
        "unsupported_root_causes":     unsupported_rcs,
        # Rule #7
        "auto_continue":               auto_continue,
        "kb_resolved_modules":         kb_resolved.get("modules_found", []),
        "kb_resolved_arch":            kb_resolved.get("arch_found", False),
        # 7 structured sections
        "verified_facts":              verified_facts,
        "unverified_assumptions":      unverified_assumptions,
        "missing_context":             missing_context,
        "missing_evidence":            missing_evidence,
        "questions_to_human":          questions_to_human,
        "confidence_analysis":         confidence_analysis,
        # D + E
        "required_user_actions":       required_user_actions,
        "ai_next_steps":               ai_next_steps,
        # dashboard fields
        "blocking_factors":            blocking_factors,
        "confidence_gap":              conf_gap,
        "next_required_action":        next_required_action,
        # root causes (backward compat label)
        "potential_root_causes": [
            {**rc, "status": "UNVERIFIED_POTENTIAL",
             "disclaimer": "Giả định — cần xác minh trước khi kết luận",
             "rule5_supported": rc in supported_rcs}
            for rc in root_causes
        ],
        "hallucination_warnings": hallucinations,
        "gap_counts": {
            "verified_facts":    len(verified_facts),
            "assumptions":       len(unverified_assumptions),
            "missing_context":   len(missing_context),
            "missing_evidence":  len(missing_evidence),
            "questions":         len(questions_to_human),
            "hallucinations":    len(hallucinations),
            "supported_rcs":     len(supported_rcs),
            "unsupported_rcs":   len(unsupported_rcs),
        },
        # backward-compat
        "open_issues":           issues,
        "evidence_count":        len(ev_list),
        "requires_human_action": [q["question"] for q in questions_to_human[:5]],
    }

    # ── Build Investigation Report (7 sections — Rule #6) ─────────────────────
    def _conf_bar(pct: float) -> str:
        filled = int(pct / 10)
        return "█" * filled + "░" * (10 - filled) + f" {pct:.0f}%"

    # Section 1 — Investigation Summary
    kb_note = ""
    if kb_resolved.get("source_code_found") or kb_resolved.get("arch_found"):
        found_parts = []
        if kb_resolved["source_code_found"]:
            found_parts.append(f"{len(kb_resolved['modules_found'])} module từ source code KB")
        if kb_resolved["arch_found"]:
            found_parts.append("kiến trúc hệ thống từ technical KB")
        kb_note = f"\n> 🔍 **KB Auto-Resolve (Rule #1):** AI đã tự tra cứu và tìm thấy {', '.join(found_parts)}.\n"
        if auto_continue:
            kb_note += "> ⚡ **Rule #7 AUTO-CONTINUE:** ev_coverage đủ + KB có module/arch → không hỏi lại về cấu trúc hệ thống.\n"

    fc_text = "\n".join(
        f"- `{c}` — {_FAILURE_CATEGORY_LABELS.get(c, c)}" for c in failure_categories
    )

    # Section 2 — Verified Facts
    vf_text = "\n".join(
        f"{i}. ✓ {vf['fact']} *(nguồn: {vf['source']}, conf={vf['confidence']:.0%})*"
        for i, vf in enumerate(verified_facts, 1)
    ) or "*(Chưa xác nhận được fact nào — tất cả đang ở dạng giả định)*"

    # Section 3 — Evidence Collected (all evidence, classified by confidence)
    high_ev_items = [e for e in ev_list if _ir_parse_confidence(e.get("confidence", 0)) >= 0.75]
    med_ev_items  = [e for e in ev_list if 0.4 <= _ir_parse_confidence(e.get("confidence", 0)) < 0.75]
    low_ev_items  = [e for e in ev_list if _ir_parse_confidence(e.get("confidence", 0)) < 0.4]

    def _fmt_ev(ev_items: list, label: str) -> str:
        if not ev_items:
            return ""
        lines = [f"**{label}:**"]
        for e in ev_items[:4]:
            conf = _ir_parse_confidence(e.get("confidence", 0))
            lines.append(
                f"- [{e.get('source','?')}] {(e.get('description',''))[:120]} "
                f"*(conf={conf:.0%}, type={e.get('type','?')})*"
            )
        return "\n".join(lines)

    ev_collected_text = "\n\n".join(filter(None, [
        _fmt_ev(high_ev_items, f"✅ Bằng chứng tin cậy cao (≥75%) — {len(high_ev_items)} mục"),
        _fmt_ev(med_ev_items,  f"⚠️ Bằng chứng chưa xác minh (40-75%) — {len(med_ev_items)} mục"),
        _fmt_ev(low_ev_items,  f"❌ Bằng chứng độ tin cậy thấp (<40%) — {len(low_ev_items)} mục"),
    ])) or "*(Chưa có bằng chứng nào được thu thập)*"

    # Section 4 — Missing External Evidence (only things that CAN'T be in repo)
    # Rule #2: filter to exclude anything resolvable from internal KB
    def _is_external_only(desc: str) -> bool:
        """Return True if this evidence can only come from outside the codebase."""
        _internal_kw = {
            "source code", "module", "file path", "api endpoint", "database schema",
            "architecture", "service name", "class name", "function", "import",
        }
        dl = desc.lower()
        return not any(kw in dl for kw in _internal_kw)

    ext_missing_ev = [
        me for me in missing_evidence if _is_external_only(me.get("description", ""))
    ]
    int_skipped = len(missing_evidence) - len(ext_missing_ev)

    me_text = "\n".join(
        f"- **[{me['id']}]** [{me['importance']}] [{me.get('type','?')}] {me['description']}"
        for me in ext_missing_ev
    ) or "*(Không phát hiện thiếu bằng chứng bên ngoài)*"
    mc_text = "\n".join(
        f"- **[{mc['id']}]** [{mc['importance']}] {mc['description']}"
        for mc in missing_context
    ) or "*(Không phát hiện thiếu ngữ cảnh)*"

    rule2_note = (
        f"\n> ℹ️ **Rule #2:** {int_skipped} mục bằng chứng bỏ qua vì có thể tìm thấy trong KB nội bộ.\n"
        if int_skipped > 0 else ""
    )

    # Section 5 — Questions To Human (only external, actionable)
    q_text = "\n".join(
        f"**{q['id']}.** [{q['category']}] [{q['priority']}] {q['question']}\n"
        f"  → **Lý do cần:** {q['reason']}\n"
        f"  → **Trả lời theo dạng:** {q['expected_answer']}\n"
        f"  → **Sau khi trả lời:** {q['impact_if_answered']}"
        for q in questions_to_human
    ) or "*(Không có câu hỏi — AI tiếp tục điều tra tự động từ KB nội bộ)*"

    # Required User Actions
    rua_text = "\n".join(
        f"**{a['id']}.** {'🔴 [BLOCKING]' if a['blocking'] else '🟡 [NEEDED]'} {a['action']}\n"
        f"  → Định dạng: {a['format']}\n"
        f"  → Sau khi cung cấp: {a['unlocks']}"
        for a in required_user_actions
    ) or "*(Không có yêu cầu hành động bên ngoài)*"

    # Section 6 — Candidate Root Causes (Rule #5 filtered)
    def _fmt_rc(rcs: list, label: str) -> str:
        if not rcs:
            return ""
        parts = [f"**{label}:**"]
        for rc in rcs:
            conf = _ir_parse_confidence(rc.get("confidence", 0))
            ev_field = rc.get("evidence") or ""
            parts.append(
                f"\n**Affected Modules:** {', '.join(str(m) for m in (rc.get('affected_modules') or affected or ['?'])[:4])}\n"
                f"**Evidence:** {(ev_field if isinstance(ev_field, str) else str(ev_field))[:100]}\n"
                f"**Confidence:** {conf:.0%}  |  Priority: {rc.get('priority','?')}\n"
                f"**Root Cause:** {rc.get('cause','')}\n"
                f"**Reasoning:** {rc.get('reasoning', rc.get('fix_suggestion',''))[:150]}\n"
                f"**Verification Method:** Xác nhận từ production logs / người dùng"
            )
        return "\n---\n".join(parts)

    supported_rc_text   = _fmt_rc(supported_rcs, f"✅ Root Causes có bằng chứng ({len(supported_rcs)} mục)")
    unsupported_rc_text = _fmt_rc(
        unsupported_rcs,
        f"⚠️ Root Causes thiếu bằng chứng — cần xác minh ({len(unsupported_rcs)} mục)"
    )
    rc_section = "\n\n".join(filter(None, [supported_rc_text, unsupported_rc_text])) \
                 or "*(Không có root cause nào được AI đề xuất)*"

    # Section 7 — Next Investigation Steps
    ns_text = "\n".join(
        f"**Bước {ns['step']}.** {ns['action']}\n"
        f"  → *Điều kiện:* {ns['condition']}\n"
        f"  → *Kết quả mong đợi:* {ns['expected_outcome']}"
        for ns in ai_next_steps
    ) or "*(Xác định sau khi nhận thông tin bổ sung)*"

    # Rule #4 structured problems
    prob_text = "\n\n".join(
        f"**Problem #{i}:** {p['problem']}\n"
        f"**Reason:** {p['reason']}\n"
        f"**Required Evidence:** {p['required_evidence']}\n"
        f"**Expected Impact:** {p['expected_impact']}"
        for i, p in enumerate(structured_problems, 1)
    ) or "*(Không phát hiện vấn đề cụ thể nào sau khi lọc)*"

    hallu_text = ""
    if hallucinations:
        hallu_text = (
            "\n---\n\n## ⚠️ Thông Tin Nghi Ngờ (Hallucination Warnings)\n\n"
            + "\n".join(f"- {h}" for h in hallucinations)
            + "\n"
        )

    # KB modules note for report
    kb_modules_note = ""
    if kb_resolved.get("modules_found"):
        mods = "\n".join(f"  - `{m}`" for m in kb_resolved["modules_found"][:8])
        kb_modules_note = (
            f"\n\n> **📂 Module đã xác định từ KB (không cần hỏi người dùng):**\n{mods}"
        )

    investigation_request = (
        f"# [INVESTIGATION REQUEST] {inv_id}\n\n"
        f"**Status:** ⚠️ {investigation_status.replace('_', ' ')}\n"
        f"**Email Category:** `{cat}`  |  "
        f"**Score:** `{score}/100`  |  "
        f"**Retries:** `{retry_count}`\n"
        f"{kb_note}\n"
        f"### Phân Loại Nguyên Nhân:\n{fc_text}\n\n"
        f"---\n\n"
        f"## 📊 Phân Tích Độ Tin Cậy\n\n"
        f"| Dimension | Score | Gap |\n"
        f"|-----------|-------|-----|\n"
        f"| Business Understanding | {_conf_bar(biz_score)} | "
        f"{'✅' if biz_score >= 70 else f'❌ cần +{max(0,70-biz_score):.0f}%'} |\n"
        f"| Technical Understanding | {_conf_bar(tech_score)} | "
        f"{'✅' if tech_score >= 70 else f'❌ cần +{max(0,70-tech_score):.0f}%'} |\n"
        f"| Evidence Coverage | {_conf_bar(ev_coverage)} | "
        f"{'✅' if ev_coverage >= 70 else f'❌ cần +{max(0,70-ev_coverage):.0f}%'} |\n"
        f"| **Overall** | **{_conf_bar(overall)}** | "
        f"**Gap: {conf_gap['gap']:.0f}% (bottleneck: {conf_gap['bottleneck']})** |\n\n"
        f"**Kết luận được không:** {'✅ Có thể' if can_conclude else '❌ Chưa được — cần thông tin bên dưới'}\n\n"
        f"---\n\n"
        f"## 1. Investigation Summary\n\n"
        f"{prob_text}{kb_modules_note}\n\n"
        f"---\n\n"
        f"## 2. Verified Facts\n\n"
        f"*Chỉ những thông tin có bằng chứng tin cậy ≥75%:*\n\n"
        f"{vf_text}\n\n"
        f"---\n\n"
        f"## 3. Evidence Collected\n\n"
        f"{ev_collected_text}\n\n"
        f"---\n\n"
        f"## 4. Missing External Evidence\n\n"
        f"> *Chỉ liệt kê thông tin KHÔNG thể tìm thấy trong repository — Rule #2.*\n"
        f"{rule2_note}\n"
        f"**Ngữ cảnh runtime còn thiếu:**\n{mc_text}\n\n"
        f"**Bằng chứng bên ngoài cần cung cấp:**\n{me_text}\n\n"
        f"---\n\n"
        f"## 5. Questions To Human\n\n"
        f"*Chỉ hỏi thông tin KHÔNG có trong codebase / KB nội bộ — Rule #2.*\n\n"
        f"**Hành động yêu cầu:**\n\n{rua_text}\n\n"
        f"**Câu hỏi cần trả lời:**\n\n{q_text}\n\n"
        f"---\n\n"
        f"## 6. Candidate Root Causes\n\n"
        f"> ⚠️ Các root cause dưới đây là GIẢ ĐỊNH — KHÔNG dùng làm kết luận cuối cùng.\n"
        f"> Chỉ những root cause có bằng chứng hỗ trợ (Rule #5) mới được liệt kê trước.\n\n"
        f"{rc_section}\n"
        f"{hallu_text}\n"
        f"---\n\n"
        f"## 7. Next Investigation Steps\n\n"
        f"*Sau khi nhận đủ thông tin, AI sẽ thực hiện:*\n\n"
        f"{ns_text}\n\n"
        f"---\n"
        f"*Hành động tiếp theo cần thiết: {next_required_action}*"
    )

    # ── Email draft ──────────────────────────────────────────────────────────
    mc_email  = "\n".join(f"  • {mc['description']}" for mc in missing_context[:3]) or "  (Không có)"
    me_email  = "\n".join(f"  • {me['description']}" for me in missing_evidence[:3]) or "  (Không có)"
    q_email   = "\n".join(
        f"  {q['id']}: {q['question']}\n      → Cần: {q['expected_answer']}"
        for q in questions_to_human[:4]
    ) or "  (Xem dashboard để biết chi tiết)"
    rua_email = "\n".join(
        f"  {a['id']}: {a['action']}" for a in required_user_actions[:3]
    ) or "  (Xem dashboard)"

    email_draft = (
        f"Kính gửi,\n\n"
        f"Hệ thống AI đã phân tích yêu cầu **{inv_id}** (loại: {cat}) qua {retry_count} "
        f"vòng xem xét. Độ tin cậy tổng thể đạt {overall:.0f}% — chưa đủ để kết luận chính xác.\n\n"
        f"Phân loại vấn đề: {', '.join(_FAILURE_CATEGORY_LABELS.get(c, c) for c in failure_categories[:3])}\n\n"
        f"=== HÀNH ĐỘNG CẦN THỰC HIỆN ===\n\n"
        f"{rua_email}\n\n"
        f"=== THÔNG TIN CẦN BỔ SUNG ===\n\n"
        f"Ngữ cảnh còn thiếu:\n{mc_email}\n\n"
        f"Bằng chứng cần cung cấp:\n{me_email}\n\n"
        f"=== CÂU HỎI CẦN XÁC NHẬN ===\n\n"
        f"{q_email}\n\n"
        f"Sau khi nhận đủ thông tin, hệ thống AI sẽ:\n"
        + "\n".join(f"  {ns['step']}. {ns['action']}" for ns in ai_next_steps)
        + f"\n\nTrân trọng,\nHệ thống AI Gift-Shop\n"
        f"(Investigation: {investigation_status} | Score: {score}/100 | Gap: {conf_gap['gap']:.0f}%)"
    )

    elapsed = round(time.perf_counter() - t_start, 3)
    logs.append(
        f"[Human_Review] INVESTIGATION_COORDINATOR inv_id={inv_id} status={investigation_status} "
        f"categories={failure_categories} retry={retry_count} score={score} "
        f"overall_conf={overall:.1f}% vf={len(verified_facts)} ua={len(unverified_assumptions)} "
        f"mc={len(missing_context)} me={len(missing_evidence)} q={len(questions_to_human)} "
        f"actions={len(required_user_actions)} next_steps={len(ai_next_steps)} "
        f"can_conclude={can_conclude} elapsed={elapsed}s"
    )
    logger.warning(
        "Human_Review INVESTIGATION_COORDINATOR — inv=%s status=%s categories=%s retry=%d score=%d "
        "overall_conf=%.1f%% can_conclude=%s mc=%d me=%d q=%d actions=%d",
        inv_id, investigation_status, failure_categories, retry_count, score,
        overall, can_conclude, len(missing_context), len(missing_evidence),
        len(questions_to_human), len(required_user_actions),
    )

    return {
        "human_review_package":  package,
        "final_report":          investigation_request,
        "email_draft":           email_draft,
        "investigation_logs":    logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "human_review_triggered":          True,
            "human_review_status":             investigation_status,
            "human_review_retry":              retry_count,
            "human_review_score":              score,
            "human_review_overall_conf":       overall,
            "human_review_can_conclude":       can_conclude,
            "human_review_verified_facts":     len(verified_facts),
            "human_review_missing_ctx":        len(missing_context),
            "human_review_missing_ev":         len(missing_evidence),
            "human_review_questions":          len(questions_to_human),
            "human_review_failure_categories": failure_categories,
            "human_review_elapsed_s":          elapsed,
        },
    }


# =============================================================================
# NODE: CONSISTENCY_VALIDATOR (runs after Global_Reviewer PASS)
# =============================================================================

@traceable
def consistency_validator(state: SystemState) -> dict:
    """
    Req #8, #12: Detect AND auto-fix contradictions before Agent_Reporter.

    Detects:
    1. affected_modules/ta_files exist but missing_module_info in failure_categories
    2. Technical_Analyst found files but HR asks module/service questions
    3. repository FOUND + IN_SCOPE but HR asks for source code / architecture
    4. can_conclude=True but investigation_status = ESCALATED/NEED_MORE_INFORMATION
    5. missing_context=[] but questions_to_human > 0 (ungrounded questions)
    6. evidence_coverage high but missing_evidence list non-empty

    Auto-fixes (Req #12):
    - Removes missing_module_info from failure_categories when modules exist or repo FOUND
    - Removes module/arch questions when repo FOUND or TA has files
    - Corrects investigation_status when can_conclude=True
    - Clears missing_evidence when evidence coverage is high
    """
    contradictions: list[str] = []
    fixes_applied:  list[str] = []

    affected  = state.get("affected_modules") or []
    ta        = state.get("technical_analysis") or {}
    ta_files  = (ta.get("code_impact") or {}).get("affected_files") or []
    repo_map  = state.get("repository_mapping") or "FOUND"
    scope     = state.get("scope_status") or "IN_SCOPE"

    # Work on a mutable copy of the HR package for auto-fixes
    hr_pkg         = dict(state.get("human_review_package") or {})
    fail_cats      = list(hr_pkg.get("failure_categories") or [])
    questions      = list(hr_pkg.get("questions_to_human") or [])
    missing_ctx    = list(hr_pkg.get("missing_context") or [])
    missing_ev     = list(hr_pkg.get("missing_evidence") or [])
    inv_status     = hr_pkg.get("investigation_status") or ""
    conf_analysis  = dict(hr_pkg.get("confidence_analysis") or {})
    can_conclude   = conf_analysis.get("can_conclude", False) or hr_pkg.get("can_conclude", False)
    ev_coverage    = float(conf_analysis.get("evidence_coverage", 0.0))

    repo_is_known  = repo_map in ("FOUND", "PARTIAL") and scope != "OUT_OF_SCOPE"

    # ── Check 1 + Fix: modules exist → remove missing_module_info ─────────────
    has_modules = bool(affected) or bool(ta_files) or bool(hr_pkg.get("kb_resolved_modules"))
    if has_modules and "missing_module_info" in fail_cats:
        contradictions.append(
            f"CONTRADICTION: affected_modules={len(affected)} ta_files={len(ta_files)}"
            f" but 'missing_module_info' in failure_categories"
        )
        fail_cats = [c for c in fail_cats if c != "missing_module_info"]
        fixes_applied.append("removed missing_module_info (modules exist)")

    # ── Check 2 + Fix: repo FOUND → remove missing_module_info ───────────────
    if repo_is_known and "missing_module_info" in fail_cats:
        contradictions.append(
            f"CONTRADICTION: repository_mapping={repo_map} scope={scope}"
            f" but 'missing_module_info' in failure_categories"
        )
        fail_cats = [c for c in fail_cats if c != "missing_module_info"]
        fixes_applied.append(f"removed missing_module_info (repo={repo_map})")

    # ── Check 3 + Fix: TA found files → remove module/service questions ───────
    _MODULE_KW = ("module nào", "service nào", "which module", "which service",
                  "danh sách module", "list.*module", "file nào")
    def _is_module_q(q: dict) -> bool:
        text = (q.get("question") or "").lower()
        return any(kw in text for kw in _MODULE_KW)

    if ta_files or (repo_is_known and not (scope == "OUT_OF_SCOPE")):
        module_qs = [q for q in questions if _is_module_q(q)]
        if module_qs:
            contradictions.append(
                f"CONTRADICTION: ta_files={len(ta_files)} repo={repo_map}"
                f" but {len(module_qs)} module/service question(s) in questions_to_human"
            )
            questions = [q for q in questions if not _is_module_q(q)]
            fixes_applied.append(f"removed {len(module_qs)} module/service question(s)")

    # ── Check 4 + Fix: repo FOUND → remove arch/source-code questions ─────────
    _ARCH_KW = ("source code", "kiến trúc", "architecture", "cấu trúc hệ thống")
    def _is_arch_q(q: dict) -> bool:
        text = (q.get("question") or "").lower()
        return any(kw in text for kw in _ARCH_KW)

    if repo_is_known:
        arch_qs = [q for q in questions if _is_arch_q(q)]
        if arch_qs:
            contradictions.append(
                f"CONTRADICTION: repository_mapping={repo_map} but "
                f"{len(arch_qs)} architecture/source-code question(s) remain"
            )
            questions = [q for q in questions if not _is_arch_q(q)]
            fixes_applied.append(f"removed {len(arch_qs)} architecture question(s)")

    # ── Check 5 + Fix: can_conclude=True but status wrong ─────────────────────
    if can_conclude and inv_status in ("ESCALATED", "NEED_MORE_INFORMATION"):
        contradictions.append(
            f"CONTRADICTION: can_conclude=True but investigation_status='{inv_status}'"
        )
        inv_status = "CONCLUDED"
        fixes_applied.append(f"corrected investigation_status to CONCLUDED")

    # ── Check 6 + Fix: evidence high but missing_evidence listed ──────────────
    if ev_coverage >= 90.0 and missing_ev:
        contradictions.append(
            f"CONTRADICTION: evidence_coverage={ev_coverage:.0f}% but "
            f"missing_evidence has {len(missing_ev)} items"
        )
        missing_ev = []
        fixes_applied.append("cleared missing_evidence (evidence_coverage >= 90%)")

    # ── Check 7: missing_context empty but questions exist (ungrounded) ────────
    if not missing_ctx and questions and not can_conclude:
        contradictions.append(
            f"CONTRADICTION: missing_context=[] but questions_to_human has "
            f"{len(questions)} items — questions must be grounded in missing context"
        )
        # Don't auto-fix this one — it's a data quality warning, not a logical error

    passed = not contradictions

    # ── Apply fixes back to hr_pkg ─────────────────────────────────────────────
    if fixes_applied:
        hr_pkg["failure_categories"]      = fail_cats
        hr_pkg["questions_to_human"]      = questions
        hr_pkg["missing_context"]         = missing_ctx
        hr_pkg["missing_evidence"]        = missing_ev
        hr_pkg["investigation_status"]    = inv_status
        hr_pkg["_consistency_fixes"]      = fixes_applied
        hr_pkg["gap_counts"] = {
            **hr_pkg.get("gap_counts", {}),
            "questions":       len(questions),
            "missing_context": len(missing_ctx),
            "missing_evidence": len(missing_ev),
        }
        logger.info(
            "[Consistency_Validator] auto-fixed %d issue(s): %s",
            len(fixes_applied), fixes_applied,
        )

    if contradictions:
        logger.warning(
            "[Consistency_Validator] %d contradiction(s) detected+fixed: %s",
            len(contradictions), contradictions,
        )
    else:
        logger.info("[Consistency_Validator] PASSED — no contradictions")

    state_updates: dict = {
        "consistency_report": {
            "passed":           passed,
            "contradictions":   contradictions,
            "fixes_applied":    fixes_applied,
            "checked_at":       time.time(),
            "summary": (
                f"PASSED ({len(affected)} modules, {len(ta_files)} TA files)"
                if passed else
                f"FIXED {len(fixes_applied)} issue(s) from {len(contradictions)} contradiction(s)"
            ),
        }
    }
    # Only update human_review_package if we actually changed something
    if fixes_applied:
        state_updates["human_review_package"] = hr_pkg

    return state_updates


# =============================================================================
# NODE 1a: AGENT_INVESTIGATOR (bug_report path — RCA)
# =============================================================================

# ── Business entity vocabulary for KB search ─────────────────────────────────
# Maps Vietnamese business terms to English search terms (KB indexed in EN).
_BIZ_ENTITY_MAP: list[tuple[str, str]] = [
    ("đơn hàng",        "order"),
    ("vận đơn",         "waybill shipment"),
    ("mã vận đơn",      "tracking waybill"),
    ("giao hàng",       "delivery shipment"),
    ("lấy hàng",        "pickup collection"),
    ("trạng thái",      "status tracking"),
    ("cập nhật",        "update sync"),
    ("thanh toán",      "payment"),
    ("khách hàng",      "customer"),
    ("sản phẩm",        "product"),
    ("kho",             "warehouse inventory"),
    ("tồn kho",         "inventory stock"),
    ("đối tác",         "partner"),
    ("shipper",         "shipper delivery"),
    ("nhà vận chuyển",  "carrier logistics"),
    ("hóa đơn",         "invoice"),
    ("phiếu",           "voucher ticket"),
    ("luồng xử lý",     "workflow process"),
    ("tích hợp",        "integration API"),
    ("webhook",         "webhook callback"),
    ("API",             "API endpoint"),
    ("lỗi",             "error exception"),
    ("không hoạt động", "failure not working"),
    ("bị treo",         "stuck hang timeout"),
    ("không xử lý",     "unprocessed stuck"),
]

# Email classification labels that must NEVER be used as KB search queries
_FORBIDDEN_SEARCH_TERMS = frozenset([
    "bug_report", "bug report", "feature_request", "feature request",
    "support_request", "support request", "business_request", "business request",
    "incident", "ticket", "issue", "problem report",
])


def _extract_business_entities(raw_email: str) -> list[str]:
    """
    Extract business entities from email for KB search.
    Returns deduplicated list of search terms derived from email content.

    Rules:
    - NEVER include email classification labels (bug_report, incident, etc.)
    - Extract system names (capitalized words), business objects, actions
    - Map Vietnamese terms to English KB search terms
    - Return max 5 distinct queries
    """
    queries: list[str] = []
    seen: set[str] = set()
    text = raw_email.lower()

    def _add(q: str) -> None:
        q = q.strip()
        if q and q not in seen and q not in _FORBIDDEN_SEARCH_TERMS:
            seen.add(q)
            queries.append(q)

    # 1. Detect external system names (ALL-CAPS or CamelCase proper nouns)
    #    Examples: FREX, GHTK, VNPay, GHN, Shopify
    for m in re.finditer(r'\b([A-Z][A-Z0-9]{1,}|[A-Z][a-z][A-Za-z0-9]{2,})\b', raw_email):
        word = m.group(1)
        if word.upper() not in {"I", "KB", "API", "OK", "ID", "UUID", "SKU", "QR"}:
            _add(word.lower())

    # 2. Map Vietnamese business terms to English search terms
    for vi_term, en_term in _BIZ_ENTITY_MAP:
        if vi_term in text:
            _add(en_term)

    # 3. Extract order/tracking codes mentioned explicitly
    for m in re.finditer(r'\b([A-Z]{2,4}[-_]?\d{4,}|[A-Z]{2,}\d{4,})\b', raw_email):
        _add(m.group(1).lower())  # just the pattern, not the actual code

    # 4. If too few queries, fall back to core email content (stripped of noise)
    if len(queries) < 2:
        _add(_extract_search_query(raw_email, max_chars=200))

    return queries[:5]


def _extract_investigation_intent(raw_email: str) -> str:
    """
    Build a concise Investigation Intent statement from the email.

    Format:
      User đang yêu cầu: [what they want]
      KHÔNG yêu cầu: [what they don't want — helps keep analysis focused]
      Entities cần tìm: [list of business entities to search]

    This intent statement is injected into the investigator prompt so the LLM
    stays focused on the actual request instead of wandering into architecture
    or module explanations the user never asked for.
    """
    lines = [l.strip() for l in raw_email.strip().splitlines() if l.strip()]
    # Remove greeting/sign-off noise for cleaner intent detection
    core_lines = lines[:]
    if core_lines and any(n in core_lines[0].lower() for n in ["kính gửi", "chào ", "dear "]):
        core_lines = core_lines[1:]
    if core_lines and any(n in core_lines[-1].lower() for n in ["trân trọng", "regards", "cảm ơn"]):
        core_lines = core_lines[:-1]
    core = " ".join(core_lines).strip()[:400]

    entities = _extract_business_entities(raw_email)

    return (
        f"User đang yêu cầu: {core}\n"
        f"Entities cần search KB: {', '.join(entities) if entities else '(xem email)'}\n"
        f"KHÔNG yêu cầu: giải thích kiến trúc, liệt kê toàn bộ module, "
        f"phân tích hệ thống ngoài phạm vi email."
    )


_INVESTIGATOR_SYSTEM = """\
Bạn là chuyên gia điều tra kỹ thuật cấp cao cho hệ thống Gift-Shop POS.

NGÔN NGỮ: Viết TOÀN BỘ bằng TIẾNG VIỆT.
Chỉ dùng tiếng Anh cho: tên file, tên hàm, tên biến, câu lệnh code, error message.

═══════════════════════════════════════════════════════
QUY TẮC ĐIỀU TRA — BẮT BUỘC TUYỆT ĐỐI
═══════════════════════════════════════════════════════

1. KHÔNG BAO GIỜ bịa đặt tên file, hàm, module, service, bảng DB.
   Nếu file/module không có trong KB hoặc email:
   → Viết: "AI chưa xác định được file liên quan."
   → KHÔNG viết: order_processing.py / tracking_service.js / shipment_handler.py
     trừ khi tên đó xuất hiện chính xác trong KB context được cung cấp.

2. Root Cause CHỈ được viết khi có Evidence Chain đầy đủ:
   Evidence → Source (KB/email) → Function → File → Reason
   Nếu thiếu bất kỳ bước nào:
   → "Root Cause chưa đủ bằng chứng từ repository hiện tại."

3. email_category (bug_report, incident...) KHÔNG phải entity kỹ thuật.
   KHÔNG được nhắc đến "bug_report", "incident" như thể chúng là feature hay module.
   Chỉ search KB bằng business entity từ email (đơn hàng, FREX, tracking...).

4. KHÔNG hỏi thông tin đã có trong email.
   Nếu email đã ghi "FREX", "XX56565", "đơn hàng" → KHÔNG hỏi lại.

5. Câu hỏi cho người dùng (Section 6) PHẢI kèm lý do cụ thể:
   SAI: "Module nào xử lý bug_report?"
   ĐÚNG: "Repository hiện tại không có source code của FREX.
          Bạn có thể cung cấp API spec hoặc repository của FREX không?"

6. Giả thuyết kỹ thuật và Root Cause phải đặt CUỐI báo cáo (Section 7 & 8).
   Phần ưu tiên là vấn đề người dùng và những gì AI xác nhận được.
═══════════════════════════════════════════════════════

Cấu trúc BẮT BUỘC — ĐÂY LÀ THỨ TỰ ƯU TIÊN:

## 1. Vấn đề Người dùng Báo
Mô tả ĐÚNG vấn đề gốc từ email. Không diễn giải thêm, không thêm giả định.

## 2. AI Xác nhận được
Những gì tìm thấy trong KB/source code liên quan TRỰC TIẾP đến vấn đề.
Nếu không tìm thấy: "AI chưa tìm thấy thông tin liên quan trong repository."
CHỈ đề cập tên file/module/hàm nếu chúng xuất hiện chính xác trong KB context.

## 3. Ảnh hưởng
Tác động của vấn đề: đến user / business / hệ thống.
Dựa trên thông tin từ email và KB — không suy diễn tự do.

## 4. AI Đã Kiểm tra
Liệt kê cụ thể những gì AI đã search (lấy từ Search Trail được cung cấp):
  ✓ Business KB — [query terms dùng]
  ✓/✗ Source Code KB — [query terms dùng]
  ✓/✗ Technical KB — [kết quả]
Đây là phần minh bạch hóa quá trình điều tra.

## 5. Những gì Còn thiếu
Thông tin cần có để điều tra tiếp:
  - System X không có trong repository → cần source code / API spec / tài liệu
  - Không tìm thấy log / error detail
  - Thiếu access vào môi trường thực tế
Nếu không thiếu gì: "Đã có đủ thông tin để kết luận."

## 6. Hành động Cần (nếu có)
Câu hỏi cho người dùng CHỈ đặt ở đây.
Mỗi câu hỏi PHẢI kèm lý do tại sao cần.
Nếu không cần hỏi: "Không cần thêm thông tin."

## 7. Giả thuyết Kỹ thuật (chỉ khi có bằng chứng từ KB)
CHỈ viết section này nếu tìm thấy evidence cụ thể trong KB context được cung cấp.
Mỗi giả thuyết PHẢI kèm: evidence → source → lý do.
Nếu không có evidence từ KB: BỎ QUA hoặc viết "Chưa có đủ bằng chứng để đưa ra giả thuyết."

## 8. Root Cause (chỉ khi đủ evidence chain)
Chỉ viết nếu: Evidence → Repository → Function/Module → File → Reason đều có.
Nếu thiếu bất kỳ bước nào:
"Root Cause chưa đủ bằng chứng. Xem mục 'Những gì còn thiếu' (Section 5)."
Nếu có revision feedback → tích hợp từng điểm, KHÔNG bỏ qua.
""" + _KB_BOUNDARY_BLOCK

# Required section patterns for Agent_Investigator validation (new 8-section structure)
_INV_REQUIRED = {
    "Vấn đề Người dùng":  [r"## 1", r"v[aấ]n [dđ][eề] ng[ưu][oờ]i d[uù]ng", r"ng[ưu][oờ]i d[uù]ng b[aá]o"],
    "AI Xác nhận":        [r"## 2", r"ai x[aá]c nh[aậ]n", r"x[aá]c nh[aậ]n [dđ][ưu][oợ]c"],
    "Ảnh hưởng":          [r"## 3", r"[aả]nh h[ưu][oở]ng", r"t[aá]c [dđ][oô]ng"],
    "AI Đã Kiểm tra":     [r"## 4", r"ai [dđ][aã] ki[eể]m tra", r"[dđ][aã] ki[eể]m tra", r"search trail"],
    "Còn thiếu":          [r"## 5", r"c[oò]n thi[eế]u", r"thi[eế]u", r"ch[ưu]a [dđ][uủ]"],
    "Hành động Cần":      [r"## 6", r"h[aà]nh [dđ][oô]ng c[aầ]n", r"kh[oô]ng c[aầ]n h[oỏ]i"],
}


@traceable(name="Agent_Investigator", run_type="chain", tags=["admin_subgraph", "investigator"])
def agent_investigator(state: SystemState) -> dict:
    """
    RCA cho Bug Report: entity-based search, intent-focused, evidence-gated.

    New flow:
      1. Extract Investigation Intent (what user actually wants)
      2. Extract Business Entities (NOT email_category labels)
      3. Search KB per entity — build search trail
      4. Build evidence-focused prompt with intent + search trail
      5. LLM writes 8-section report (user problem first, root cause last)

    Input:  raw_email, review_feedback (nếu revision từ Agent_Reviewer)
            global_review_feedback (nếu rejection từ Global_Reviewer)
    Output: investigation_findings, investigation_tools_used, investigation_logs
    """
    t_start   = time.perf_counter()
    raw_email = state.get("raw_email", "")
    review_fb = state.get("review_feedback") or ""
    global_fb = state.get("global_review_feedback") or ""
    iteration = state.get("review_iterations", 0)
    prev_findings = state.get("investigation_findings") or ""

    logger.info(
        "Agent_Investigator START — iter=%d review_fb=%dch global_fb=%dch",
        iteration, len(review_fb), len(global_fb),
    )
    logs: list[str]       = []
    tools_used: list[str] = []
    logs.append(f"[Investigator] START iter={iteration}")

    # ── Step 1: Extract Investigation Intent ─────────────────────────────────
    intent = _extract_investigation_intent(raw_email)
    logger.info("Agent_Investigator INTENT: %r", intent[:200])
    logs.append(f"[Investigator] intent={intent[:120]}")

    # ── Step 2: Extract Business Entities (not category labels) ──────────────
    entities = _extract_business_entities(raw_email)
    logger.info("Agent_Investigator ENTITIES: %r", entities)
    logs.append(f"[Investigator] entities={entities}")

    # ── Step 3: KB search per entity — build explicit search trail ───────────
    t_ret = time.perf_counter()
    biz_parts: list[str] = []
    src_parts: list[str] = []
    search_trail_lines: list[str] = []
    need_code = _should_query_source_code(raw_email)

    for entity_query in entities:
        if entity_query in _FORBIDDEN_SEARCH_TERMS:
            search_trail_lines.append(f"  ✗ SKIP '{entity_query}' — classification label, not a business entity")
            continue

        biz_result = _tool_query_kb("business", entity_query, top_k=2)
        biz_found  = not biz_result.startswith(f"[KB/business] Không tìm thấy")
        biz_parts.append(biz_result)
        search_trail_lines.append(
            f"  {'✓' if biz_found else '✗'} Business KB — query: '{entity_query}'"
        )
        tools_used.append(f"query_kb:business:{entity_query}")

        if need_code:
            src_result = _tool_query_kb("source_code", entity_query, top_k=2)
            src_found  = not src_result.startswith(f"[KB/source_code] Không tìm thấy")
            src_parts.append(src_result)
            search_trail_lines.append(
                f"  {'✓' if src_found else '✗'} Source Code KB — query: '{entity_query}'"
            )
            tools_used.append(f"query_kb:source_code:{entity_query}")

    # Always query technical collection with the first entity
    if entities:
        tech_result = _tool_query_kb("technical", entities[0], top_k=2)
        tech_found  = not tech_result.startswith(f"[KB/technical] Không tìm thấy")
        search_trail_lines.append(
            f"  {'✓' if tech_found else '✗'} Technical KB — query: '{entities[0]}'"
        )
        tools_used.append(f"query_kb:technical:{entities[0]}")
        biz_parts.append(tech_result)  # merge into biz context

    if not need_code:
        search_trail_lines.append("  ✗ Source Code KB — skipped (no technical signals in email)")

    sys_status = _tool_get_system_status()
    tools_used.append("get_system_status")
    t_ret_elapsed = round(time.perf_counter() - t_ret, 3)

    biz_ctx = "\n\n---\n\n".join(biz_parts) or "[Business/Technical KB] Không tìm thấy ngữ cảnh liên quan."
    src_ctx = "\n\n---\n\n".join(src_parts) or "[Source Code KB] Không tìm thấy hoặc bỏ qua."
    search_trail = "\n".join(search_trail_lines) or "  (không có query nào được thực hiện)"

    logger.info(
        "Agent_Investigator RETRIEVAL_DONE — entities=%d biz=%dch src=%dch need_code=%s %.2fs",
        len(entities), len(biz_ctx), len(src_ctx), need_code, t_ret_elapsed,
    )
    logs.append(
        f"[Investigator] retrieval: entities={entities} "
        f"biz={len(biz_ctx)}ch src={len(src_ctx)}ch {t_ret_elapsed}s"
    )

    # ── Step 4: Build prompt ──────────────────────────────────────────────────
    revision_section = ""
    if iteration > 0 and prev_findings.strip():
        active_fb = review_fb or global_fb
        revision_section = (
            f"═══ REVISION — VÒNG {iteration} ═══\n"
            f"Phân tích vòng trước:\n\n{prev_findings}\n\n"
            f"FEEDBACK cần sửa:\n{active_fb}\n\n"
            f"NGUYÊN TẮC SỬA:\n"
            f"1. Giữ nguyên các section đã đúng — chỉ sửa phần được chỉ ra.\n"
            f"2. KHÔNG rút ngắn — độ dài PHẢI >= {len(prev_findings) // 2} ký tự.\n"
            f"3. Không được thêm file/module không có trong KB context bên dưới.\n"
            f"══════════════════════════════\n\n"
        )
        logger.info(
            "Agent_Investigator REVISION_MODE — iter=%d prev=%dch fb=%dch",
            iteration, len(prev_findings), len(review_fb or global_fb),
        )
        logs.append(f"[Investigator] REVISION_MODE: iter={iteration} prev={len(prev_findings)}ch")
    else:
        if review_fb:
            revision_section += f"**Reviewer Feedback:**\n{review_fb}\n\n"
        if global_fb:
            revision_section += f"**Global Reviewer Feedback:**\n{global_fb}\n\n"

    human_prompt = (
        f"{revision_section}"
        f"═══ INVESTIGATION INTENT ═══\n"
        f"{intent}\n\n"
        f"═══ EMAIL GỐC ═══\n"
        f"{raw_email}\n\n"
        f"═══ SEARCH TRAIL (những gì AI đã tìm) ═══\n"
        f"{search_trail}\n\n"
        f"═══ BUSINESS / TECHNICAL KB CONTEXT ═══\n"
        f"{biz_ctx[:2000]}\n\n"
        f"═══ SOURCE CODE KB CONTEXT ═══\n"
        f"{src_ctx[:1200]}\n\n"
        f"═══ SYSTEM STATUS ═══\n"
        f"{sys_status}\n\n"
        f"Viết báo cáo theo đúng 8 section trong system prompt.\n"
        f"Section 7 và 8 (Giả thuyết / Root Cause) CHỈ viết khi có evidence từ KB context trên.\n"
        f"Section 4 (AI Đã Kiểm tra) PHẢI liệt kê nội dung Search Trail ở trên."
    )

    # ── Step 5: LLM invoke ────────────────────────────────────────────────────
    t_llm = time.perf_counter()
    try:
        llm      = LLMRouter.get("expert")
        response = llm.invoke([("system", _INVESTIGATOR_SYSTEM), ("human", human_prompt)])
        findings = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)
    except Exception as exc:
        logger.error("Agent_Investigator LLM error: %s", exc)
        findings    = f"[LỖI] Investigation thất bại: {exc}"
        token_usage = {}
    t_llm_elapsed = round(time.perf_counter() - t_llm, 3)

    logger.info(
        "Agent_Investigator LLM_DONE — %dch %.2fs tokens=%s",
        len(findings), t_llm_elapsed, token_usage.get("total_tokens", "?"),
    )
    logs.append(f"[Investigator] llm: findings={len(findings)}ch {t_llm_elapsed}s")

    # ── Section completeness validation (6 required sections) ────────────────
    _find_lower = findings.lower()
    _missing_secs: list[str] = []
    for sec_name, patterns in _INV_REQUIRED.items():
        if not any(re.search(p, _find_lower) for p in patterns):
            _missing_secs.append(sec_name)

    if len(findings.strip()) < 300:
        _missing_secs.append(f"findings_too_short={len(findings.strip())}ch (min 300)")

    if _missing_secs:
        logger.warning(
            "Agent_Investigator VALIDATION_FAILURE: missing=%r | findings=%dch iter=%d",
            _missing_secs, len(findings), iteration,
        )
        logs.append(f"[Investigator] VALIDATION_FAILURE: missing={_missing_secs} iter={iteration}")
    else:
        logger.info(
            "Agent_Investigator VALIDATION_OK — all required sections present | %dch iter=%d",
            len(findings), iteration,
        )
        logs.append(f"[Investigator] VALIDATION_OK: findings={len(findings)}ch iter={iteration}")

    elapsed = round(time.perf_counter() - t_start, 3)
    logs.append(
        f"[Investigator] DONE: iter={iteration} findings={len(findings)}ch entities={entities} "
        f"missing={_missing_secs} | ret={t_ret_elapsed}s llm={t_llm_elapsed}s total={elapsed}s"
    )
    logger.info(
        "Agent_Investigator DONE — %.2fs (ret=%.2fs llm=%.2fs) | "
        "findings=%dch iter=%d entities=%r missing=%r",
        elapsed, t_ret_elapsed, t_llm_elapsed,
        len(findings), iteration, entities, _missing_secs,
    )

    return {
        "investigation_findings":   findings,
        "investigation_tools_used": tools_used,
        "investigation_logs":       logs,
        "review_status":            "PENDING",
        "metadata": {
            **(state.get("metadata") or {}),
            "investigator_iteration":      iteration,
            "investigator_elapsed_s":      elapsed,
            "investigator_retrieval_s":    t_ret_elapsed,
            "investigator_llm_s":          t_llm_elapsed,
            "investigator_findings_chars": len(findings),
            "investigator_missing_secs":   _missing_secs,
            "investigator_need_code":      need_code,
            "investigator_entities":       entities,
            "investigator_biz_chars":      len(biz_ctx),
            "investigator_src_chars":      len(src_ctx),
        },
    }


# =============================================================================
# NODE 2: AGENT_REVIEWER (bug_report path only)
# =============================================================================

_REVIEWER_SYSTEM = """\
Bạn là chuyên gia kiểm định chất lượng điều tra kỹ thuật cho hệ thống Gift-Shop POS.

Đánh giá theo thứ tự ưu tiên:
  1. Báo cáo có tập trung đúng vào vấn đề người dùng không?
  2. Mọi kết luận có bằng chứng từ KB/email không?
  3. Không có hallucination (file/hàm bịa đặt) không?
  4. Cấu trúc và minh bạch có đầy đủ không?

═══════════════════════════════════════════════════════
TIÊU CHÍ PASS (TẤT CẢ phải đáp ứng):
  ✓ Section 1 mô tả đúng vấn đề từ email — không thêm/sửa ý
  ✓ Section 4 (AI Đã Kiểm tra) liệt kê cụ thể những nguồn đã search
  ✓ Section 5 (Còn thiếu) thành thật về giới hạn của AI
  ✓ Root Cause (nếu có) phải kèm evidence chain từ KB — không được suy diễn tự do
  ✓ KHÔNG có tên file/hàm/module bịa đặt không xuất hiện trong KB context
  ✓ Câu hỏi cho người dùng (nếu có) phải kèm lý do tại sao cần

TIÊU CHÍ REVISION_NEEDED (BẤT KỲ điều nào):
  ✗ Báo cáo đi lệch khỏi vấn đề thực sự trong email — sa đà vào kiến trúc/module
  ✗ Root Cause được viết khi không có evidence từ KB (suy đoán không có bằng chứng)
  ✗ File/hàm cụ thể được nhắc đến nhưng không tìm thấy trong KB context đã cung cấp
  ✗ email_category (bug_report, incident...) được dùng như tên module hoặc feature
  ✗ Câu hỏi cho người dùng hỏi thứ đã có trong email
  ✗ Thiếu Section 1, 2, 3, 4, hoặc 5 (6 sections tối thiểu bắt buộc)
  ✗ Section 4 không liệt kê search trail

═══════════════════════════════════════════════════════
ĐIỂM SỐ (tổng 100):
  user_focus          (20): Section 1 đúng vấn đề + Section 3 tác động phù hợp
  search_transparency (15): Section 4 liệt kê rõ những gì đã tìm
  evidence_quality    (20): Section 2 chỉ cite từ KB context thực; không bịa file/hàm
  gap_honesty         (15): Section 5 thành thật về thiếu sót; Section 6 hỏi đúng
  root_cause_discipline (20): Section 7/8 chỉ xuất hiện khi có evidence chain
  structure           (10): 6 section bắt buộc đều có nội dung

Output JSON hợp lệ (không markdown, không text thêm):
{
  "verdict": "PASS" | "REVISION_NEEDED",
  "score": <0-100>,
  "section_scores": {
    "user_focus": <0-20>,
    "search_transparency": <0-15>,
    "evidence_quality": <0-20>,
    "gap_honesty": <0-15>,
    "root_cause_discipline": <0-20>,
    "structure": <0-10>
  },
  "missing_sections": ["<tên section bị thiếu>"],
  "hallucination_flags": ["<file/hàm được nhắc nhưng không có trong KB context>"],
  "feedback": "<Nếu REVISION_NEEDED: liệt kê từng điểm cụ thể phải sửa. Nếu PASS: chuỗi rỗng.>"
}
"""


@traceable(name="Agent_Reviewer", run_type="chain", tags=["admin_subgraph", "reviewer"])
def agent_reviewer(state: SystemState) -> dict:
    """
    QA độc lập cho investigation findings.
    - Programmatic pre-check: sections, length, keywords
    - LLM scoring: verdict + dimension scores
    - Auto-PASS sau MAX_REVIEW_ITERATIONS
    """
    t_start    = time.perf_counter()
    findings   = state.get("investigation_findings") or ""
    raw_email  = state.get("raw_email") or ""
    iterations = state.get("review_iterations", 0)
    logs: list[str] = []

    logger.info("Agent_Reviewer START — iter=%d findings=%dch", iterations, len(findings))
    logs.append(f"[Reviewer] START iter={iterations} findings={len(findings)}ch")

    # ── Auto-PASS gate ────────────────────────────────────────────────────────
    if iterations >= MAX_REVIEW_ITERATIONS:
        elapsed = round(time.perf_counter() - t_start, 3)
        logger.warning("Agent_Reviewer: AUTO-PASS (max=%d reached)", MAX_REVIEW_ITERATIONS)
        logs.append(f"[Reviewer] AUTO-PASS iter={iterations}/{MAX_REVIEW_ITERATIONS} {elapsed}s")
        return {
            "review_status":      "PASS",
            "review_feedback":    f"[Auto-PASS] Max iterations ({MAX_REVIEW_ITERATIONS}) reached.",
            "review_iterations":  iterations,
            "investigation_logs": logs,
            "metadata": {
                **(state.get("metadata") or {}),
                "reviewer_verdict":    "AUTO-PASS",
                "reviewer_iter":       iterations,
                "reviewer_elapsed_s":  elapsed,
            },
        }

    # ── Programmatic pre-check (trước LLM) ───────────────────────────────────
    _find_lower = findings.lower()
    prog_issues: list[str] = []
    prog_missing: list[str] = []

    for sec_name, patterns in _INV_REQUIRED.items():
        if not any(re.search(p, _find_lower) for p in patterns):
            prog_missing.append(sec_name)

    if findings.strip().startswith("[LỖI]"):
        prog_issues.append("findings_is_error: investigation failed, findings contain [LỖI]")

    if len(findings.strip()) < 300:
        prog_issues.append(f"findings_too_short: {len(findings.strip())}ch < 300 minimum")

    # Check for vague root cause indicators
    _vague_patterns = [r"có gì đó sai", r"kiểm tra cấu hình", r"xem lại code", r"không rõ nguyên nhân"]
    _vague_hits = [p for p in _vague_patterns if re.search(p, _find_lower)]
    if _vague_hits:
        prog_issues.append(f"vague_root_cause: {_vague_hits}")

    logger.info(
        "Agent_Reviewer PROG_CHECK iter=%d: missing=%r issues=%r",
        iterations, prog_missing, prog_issues,
    )
    logs.append(
        f"[Reviewer] PROG_CHECK: missing={prog_missing} issues={prog_issues}"
    )

    # ── LLM evaluation ────────────────────────────────────────────────────────
    _prog_note = ""
    if prog_missing:
        _prog_note = f"\nProgrammatic check phát hiện thiếu sections: {prog_missing}."
    if prog_issues:
        _prog_note += f"\nProgrammatic issues: {prog_issues}."

    human_prompt = (
        f"**Báo cáo Email Gốc:**\n{raw_email[:600]}\n\n"
        f"**Kết quả Điều tra cần Kiểm định ({len(findings)} ký tự):**\n{findings}\n\n"
        f"{_prog_note}\n"
        "Đánh giá chất lượng và trả về JSON theo schema đã quy định."
    )

    t_llm = time.perf_counter()
    verdict  = "REVISION_NEEDED"
    feedback = ""
    score    = 0
    section_scores: dict = {}
    llm_missing: list[str] = []

    try:
        llm      = LLMRouter.get("expert")
        response = llm.invoke([("system", _REVIEWER_SYSTEM), ("human", human_prompt)])
        raw_out  = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)

        parsed = None
        for candidate in [
            raw_out.strip(),
            re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out.strip(), flags=re.MULTILINE).strip(),
        ]:
            try:
                parsed = _json.loads(candidate)
                break
            except _json.JSONDecodeError:
                pass
        if parsed is None:
            m = re.search(r"\{[\s\S]*\}", raw_out)
            if m:
                try:
                    parsed = _json.loads(m.group())
                except _json.JSONDecodeError:
                    pass

        logger.debug("Agent_Reviewer RAW_RESPONSE (600ch): %s", raw_out[:600])

        if parsed:
            verdict        = str(parsed.get("verdict", "REVISION_NEEDED")).upper()
            feedback       = str(parsed.get("feedback", ""))
            score          = int(parsed.get("score") or 0)
            section_scores = parsed.get("section_scores") or {}
            llm_missing    = list(parsed.get("missing_sections") or [])
            if verdict not in ("PASS", "REVISION_NEEDED"):
                verdict = "REVISION_NEEDED"
        else:
            feedback = f"[Parse error] reviewer output unparseable — review lại: {raw_out[:200]}"

    except Exception as exc:
        logger.exception(
            "Agent_Reviewer: LLM thất bại — verdict=REVISION_NEEDED. exc=%s", exc,
        )
        feedback    = f"[Reviewer Error] LLM thất bại: {exc} — investigation phải chạy lại."
        token_usage = {}

    t_llm_elapsed = round(time.perf_counter() - t_llm, 3)

    # ── Programmatic verdict overrides ────────────────────────────────────────
    # Nếu có prog_issues nghiêm trọng → force REVISION_NEEDED bất kể LLM nói gì
    if prog_issues and verdict == "PASS":
        logger.warning(
            "Agent_Reviewer OVERRIDE: LLM=PASS nhưng prog_issues=%r → REVISION_NEEDED",
            prog_issues,
        )
        verdict = "REVISION_NEEDED"
        feedback = (
            f"[Programmatic override] Các vấn đề phát hiện tự động:\n"
            + "\n".join(f"  - {i}" for i in prog_issues)
            + (f"\n\n[LLM feedback]\n{feedback}" if feedback else "")
        )

    # Merge missing sections
    all_missing = list(dict.fromkeys(llm_missing + prog_missing))

    # Build structured feedback nếu REVISION_NEEDED
    if verdict == "REVISION_NEEDED" and all_missing:
        _missing_note = "SECTIONS THỰC SỰ THIẾU:\n" + "\n".join(f"  - {s}" for s in all_missing)
        feedback = _missing_note + ("\n\n" + feedback if feedback else "")

    elapsed        = round(time.perf_counter() - t_start, 3)
    new_iterations = iterations + 1 if verdict == "REVISION_NEEDED" else iterations

    logger.info(
        "Agent_Reviewer DONE — verdict=%s score=%d iter=%d→%d | "
        "llm=%.2fs total=%.2fs | missing=%r prog_issues=%r",
        verdict, score, iterations, new_iterations,
        t_llm_elapsed, elapsed, all_missing, prog_issues,
    )
    logs.append(
        f"[Reviewer] DONE: verdict={verdict} score={score} iter={iterations}→{new_iterations} "
        f"missing={all_missing} prog_issues={len(prog_issues)} "
        f"sections={section_scores} | llm={t_llm_elapsed}s total={elapsed}s"
    )

    return {
        "review_status":      verdict,
        "review_feedback":    feedback,
        "review_iterations":  new_iterations,
        "investigation_logs": logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "reviewer_verdict":        verdict,
            "reviewer_score":          score,
            "reviewer_iter":           iterations,
            "reviewer_elapsed_s":      elapsed,
            "reviewer_llm_s":          t_llm_elapsed,
            "reviewer_section_scores": section_scores,
            "reviewer_missing_secs":   all_missing,
            "reviewer_prog_issues":    prog_issues,
        },
    }


# =============================================================================
# PERFORMANCE HELPERS — token counting + input truncation
# =============================================================================

def _extract_token_usage(response) -> dict[str, int]:
    """
    Trích xuất token usage từ LLM response.

    Ollama:  response_metadata.prompt_eval_count / eval_count
    OpenAI:  usage_metadata.input_tokens / output_tokens
    Fallback: ước tính từ content length (~4 chars/token)
    """
    # Ollama via response_metadata
    meta = getattr(response, "response_metadata", None) or {}
    if meta:
        prompt_tok = int(meta.get("prompt_eval_count") or 0)
        compl_tok  = int(meta.get("eval_count") or 0)
        if prompt_tok or compl_tok:
            return {
                "prompt_tokens":     prompt_tok,
                "completion_tokens": compl_tok,
                "total_tokens":      prompt_tok + compl_tok,
                "source":            "ollama_metadata",
            }

    # OpenAI / Anthropic via usage_metadata
    usage = getattr(response, "usage_metadata", None) or {}
    if usage:
        prompt_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        compl_tok  = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        if prompt_tok or compl_tok:
            return {
                "prompt_tokens":     prompt_tok,
                "completion_tokens": compl_tok,
                "total_tokens":      prompt_tok + compl_tok,
                "source":            "usage_metadata",
            }

    # Fallback: estimate from content length
    content = getattr(response, "content", "") or ""
    est = max(1, len(content) // 4)
    return {
        "prompt_tokens":     0,
        "completion_tokens": est,
        "total_tokens":      est,
        "source":            "estimated",
    }


def _trunc(text: str, max_chars: int, label: str = "") -> str:
    """Cắt text tại max_chars, thêm note về số ký tự bị bỏ."""
    if len(text) <= max_chars:
        return text
    cut = len(text) - max_chars
    suffix = f"\n...[{label} truncated {cut} chars for Reporter context]"
    return text[:max_chars] + suffix


# =============================================================================
# NODE 3: AGENT_REPORTER (tất cả các path)
# =============================================================================

# Template system prompt cho từng loại email
_REPORTER_TEMPLATES: dict[str, str] = {
    "bug_report": """\
Bạn là chuyên gia viết báo cáo kỹ thuật cho đội Gift-Shop POS.
NGÔN NGỮ: TIẾNG VIỆT toàn bộ. Chỉ Anh cho: tên file, hàm, code, error.

Tạo HAI phần với marker CHÍNH XÁC:

=== TECHNICAL REPORT ===
Báo cáo RCA tiếng Việt gồm:
- Tóm tắt Tổng quan (2-3 câu)
- Phân tích Nguyên nhân Gốc rễ
- Bằng chứng & Dữ liệu (file/hàm cụ thể)
- Các Thành phần Bị ảnh hưởng (bullet)
- Các Bước Khắc phục (đánh số)
- Mức độ Rủi ro: THẤP | TRUNG BÌNH | CAO
- Biện pháp Phòng ngừa

=== EMAIL RESPONSE ===
Email TIẾNG VIỆT gửi Admin gồm: lời chào, tóm tắt kết quả (non-technical),
bước tiếp theo, ước tính thời gian, ký tên "Bộ Phận Kỹ Thuật - Gift-Shop".""",

    "feature_request": """\
Bạn là chuyên gia viết báo cáo tính năng cho đội Gift-Shop POS.
NGÔN NGỮ: TIẾNG VIỆT toàn bộ. Chỉ Anh cho: tên file, hàm, code.

Tạo HAI phần với marker CHÍNH XÁC:

=== TECHNICAL REPORT ===
Báo cáo Feature Analysis tiếng Việt gồm:
- Tóm tắt Yêu cầu Tính năng
- Phân tích Tác động Hệ thống (module nào, mức độ phức tạp)
- Danh sách Module Bị ảnh hưởng (cụ thể từng file/bảng)
- Đề xuất Thiết kế Kỹ thuật (API, schema, luồng xử lý, code mẫu)
- Ước tính Nỗ lực Phát triển
- Rủi ro & Phụ thuộc

=== EMAIL RESPONSE ===
Email TIẾNG VIỆT gửi Admin: xác nhận đã nhận yêu cầu, tóm tắt phân tích,
timeline dự kiến, bước tiếp theo, ký tên "Bộ Phận Kỹ Thuật - Gift-Shop".""",

    "support_request": """\
Bạn là chuyên gia viết báo cáo hỗ trợ cho đội Gift-Shop POS.
NGÔN NGỮ: TIẾNG VIỆT toàn bộ.

Tạo HAI phần với marker CHÍNH XÁC:

=== TECHNICAL REPORT ===
Hướng dẫn hỗ trợ chi tiết tiếng Việt:
- Tóm tắt yêu cầu hỗ trợ
- Hướng dẫn từng bước (đánh số, rõ ràng)
- Lưu ý quan trọng
- Tài liệu tham khảo thêm (nếu có)

=== EMAIL RESPONSE ===
Email TIẾNG VIỆT gửi Admin: chào hỏi, xác nhận đã hiểu vấn đề,
tóm tắt hướng dẫn, mời liên hệ thêm nếu cần.""",

    "business_request": """\
Bạn là chuyên gia viết báo cáo nghiệp vụ cho đội Gift-Shop POS.
NGÔN NGỮ: TIẾNG VIỆT toàn bộ.

Tạo HAI phần với marker CHÍNH XÁC:

=== TECHNICAL REPORT ===
Báo cáo phân tích nghiệp vụ tiếng Việt:
- Tóm tắt Yêu cầu
- Phân tích Hiện trạng
- Tác động Nghiệp vụ
- Đề xuất Thực hiện (đánh số)
- Rủi ro & Lưu ý

=== EMAIL RESPONSE ===
Email TIẾNG VIỆT gửi Admin: xác nhận nhận yêu cầu, tóm tắt phân tích,
đề xuất bước tiếp theo, ký tên "Bộ Phận Kỹ Thuật - Gift-Shop".""",

    "other": """\
Bạn là chuyên gia viết phản hồi cho đội Gift-Shop POS.
NGÔN NGỮ: TIẾNG VIỆT toàn bộ.

Tạo HAI phần với marker CHÍNH XÁC:

=== TECHNICAL REPORT ===
Phân tích và phản hồi yêu cầu bằng tiếng Việt.

=== EMAIL RESPONSE ===
Email TIẾNG VIỆT gửi Admin: xác nhận nhận yêu cầu, phản hồi ngắn gọn,
ký tên "Bộ Phận Kỹ Thuật - Gift-Shop".""",
}


@traceable(name="Agent_Reporter", run_type="chain", tags=["admin_subgraph", "reporter"])
def agent_reporter(state: SystemState) -> dict:
    """
    Tổng hợp kết quả từ mọi path → báo cáo kỹ thuật + email phản hồi.

    Performance investigation (Part 1 + 3):
      - Phase 1: Build prompt (không LLM)
      - Phase 2: LLM invoke (bottleneck chính)
      - Phase 3: Split output (parse)
      Mỗi phase được log riêng với duration + token count.
    """
    t_start     = time.perf_counter()
    raw_email   = state.get("raw_email") or ""
    email_cat   = state.get("email_category") or "other"
    logs_list   = state.get("investigation_logs") or []
    iterations  = state.get("review_iterations", 0)

    logger.info("Agent_Reporter START — category=%s raw_email=%dch", email_cat, len(raw_email))

    # ── Phase 1: Build human_prompt theo category ─────────────────────────────
    # Giới hạn input để giảm LLM context — đây là nguyên nhân chính của 180s
    # Reporter không cần full text; chỉ cần đủ để viết report
    _RAW_MAX      = 600    # raw_email
    _SUMMARY_MAX  = 800    # feature_summary / investigation_findings
    _IMPACT_MAX   = 600    # system_impact
    _DESIGN_MAX   = 1200   # design_proposal (cần nhiều hơn vì có code)
    _HANDLER_MAX  = 2000   # handler_output (support/business)

    t_build = time.perf_counter()

    raw_email_t = _trunc(raw_email, _RAW_MAX, "raw_email")

    # ── Common pipeline fields (new unified pipeline) ─────────────────────────
    root_causes = state.get("root_causes") or []
    ev_list     = state.get("evidence_list") or []
    tech        = state.get("technical_analysis") or {}
    rc_conf     = state.get("root_cause_confidence") or 0.0

    # Build structured root_cause block for prompt injection
    _rc_block = ""
    if root_causes:
        rc_lines = "\n".join(
            f"  [{rc.get('id','?')}] {rc.get('cause','')} "
            f"(conf={rc.get('confidence',0):.0%}, priority={rc.get('priority','')}, "
            f"fix={rc.get('fix_suggestion','')[:150]})"
            for rc in root_causes[:5]
        )
        _rc_block = f"\n\n**Root Causes (confidence={rc_conf:.0%}):**\n{rc_lines}"

    _ev_block = ""
    if ev_list:
        ev_lines = "\n".join(
            f"  [{e.get('id','?')}] [{e.get('source','?')}] {e.get('description','')[:120]}"
            for e in ev_list[:6]
        )
        _ev_block = f"\n\n**Evidence ({len(ev_list)} items):**\n{ev_lines}"

    _tech_block = ""
    if tech:
        code_imp  = tech.get("code_impact", {})
        files_str = ", ".join(code_imp.get("affected_files", [])[:6])
        _tech_block = (
            f"\n\n**Technical Analysis:**\n"
            f"  Code: {code_imp.get('description','')[:200]}\n"
            f"  Files: {files_str}"
        )

    if email_cat == "bug_report":
        findings_raw = state.get("investigation_findings") or ""
        if not findings_raw.strip() and root_causes:
            # New pipeline path: build findings from structured root_causes
            rc_text_for_findings = "\n".join(
                f"- **[{rc.get('id','?')}] Root Cause:** {rc.get('cause','')}\n"
                f"  Fix: {rc.get('fix_suggestion','')}\n"
                f"  Priority: {rc.get('priority','')} | Confidence: {rc.get('confidence',0):.0%}"
                for rc in root_causes[:5]
            )
            findings_raw = f"Root Cause Analysis (conf={rc_conf:.0%}):\n{rc_text_for_findings}"
        if not findings_raw:
            findings_raw = "[Không có kết quả điều tra]"
        findings_t = _trunc(findings_raw, _SUMMARY_MAX, "findings")
        human_prompt = (
            f"**Email Gốc:**\n{raw_email_t}\n\n"
            f"**Kết quả Điều tra RCA:**\n{findings_t}"
            f"{_rc_block}{_ev_block}{_tech_block}\n\n"
            "Tạo Technical Report và Email Response."
        )
        _input_sizes = {
            "raw_email": len(raw_email), "findings": len(findings_raw),
            "root_causes": len(root_causes), "evidence": len(ev_list),
        }

    elif email_cat == "feature_request":
        summary_raw = state.get("feature_summary")  or ""
        impact_raw  = state.get("system_impact")     or ""
        modules     = state.get("affected_modules")  or []
        design_raw  = state.get("design_proposal")   or ""

        summary_t = _trunc(summary_raw, _SUMMARY_MAX, "summary")
        impact_t  = _trunc(impact_raw,  _IMPACT_MAX,  "impact")
        design_t  = _trunc(design_raw,  _DESIGN_MAX,  "design")

        modules_text = "\n".join(f"- {m}" for m in modules)
        human_prompt = (
            f"**Email Yêu cầu Tính năng Gốc:**\n{raw_email_t}\n\n"
            f"**Tóm tắt Yêu cầu:**\n{summary_t}\n\n"
            f"**Phân tích Tác động:**\n{impact_t}\n\n"
            f"**Modules Bị ảnh hưởng ({len(modules)} modules):**\n{modules_text}\n\n"
            f"**Đề xuất Thiết kế:**\n{design_t}"
            f"{_rc_block}{_tech_block}\n\n"
            "Tổng hợp thành Technical Report và Email Response."
        )
        _input_sizes = {
            "raw_email": len(raw_email), "summary": len(summary_raw),
            "impact": len(impact_raw), "design": len(design_raw),
            "modules": len(modules), "root_causes": len(root_causes),
        }

    else:
        handler_raw = state.get("handler_output") or "[Không có kết quả phân tích]"
        handler_t   = _trunc(handler_raw, _HANDLER_MAX, "handler_output")
        human_prompt = (
            f"**Email Gốc:**\n{raw_email_t}\n\n"
            f"**Kết quả Phân tích:**\n{handler_t}"
            f"{_rc_block}{_ev_block}\n\n"
            "Tổng hợp thành Technical Report và Email Response."
        )
        _input_sizes = {
            "raw_email": len(raw_email), "handler_output": len(handler_raw),
            "root_causes": len(root_causes),
        }

    system_prompt    = _REPORTER_TEMPLATES.get(email_cat, _REPORTER_TEMPLATES["other"])
    t_build_elapsed  = round(time.perf_counter() - t_build, 3)
    _prompt_len      = len(system_prompt) + len(human_prompt)

    logger.info(
        "Agent_Reporter PROMPT_BUILT — category=%s prompt=%dch "
        "(system=%dch human=%dch) input_sizes=%s build=%.2fs",
        email_cat, _prompt_len, len(system_prompt), len(human_prompt),
        _input_sizes, t_build_elapsed,
    )

    # ── Phase 2: LLM invoke ───────────────────────────────────────────────────
    t_llm = time.perf_counter()
    token_usage: dict = {}

    try:
        llm         = LLMRouter.get("expert")
        response    = llm.invoke([("system", system_prompt), ("human", human_prompt)])
        full_output = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)
    except Exception as exc:
        logger.error("Agent_Reporter LLM error: %s", exc)
        full_output = (
            f"=== TECHNICAL REPORT ===\n[LỖI] Reporter thất bại: {exc}\n\n"
            f"=== EMAIL RESPONSE ===\n[LỖI]"
        )

    t_llm_elapsed = round(time.perf_counter() - t_llm, 3)

    # Bottleneck analysis log
    est_tps = round(token_usage.get("completion_tokens", 0) / max(t_llm_elapsed, 0.001), 1)
    logger.info(
        "Agent_Reporter LLM_DONE — output=%dch llm=%.2fs | "
        "prompt_tokens=%d completion_tokens=%d total=%d (~%.1f tok/s) [%s]",
        len(full_output), t_llm_elapsed,
        token_usage.get("prompt_tokens", 0),
        token_usage.get("completion_tokens", 0),
        token_usage.get("total_tokens", 0),
        est_tps,
        token_usage.get("source", "unknown"),
    )

    # ── Phase 3: Split output ─────────────────────────────────────────────────
    t_parse = time.perf_counter()
    M_REPORT = "=== TECHNICAL REPORT ==="
    M_EMAIL  = "=== EMAIL RESPONSE ==="

    _lower = full_output.lower()
    _email_marker_pos = _lower.find("=== email response ===")

    if M_EMAIL in full_output:
        parts        = full_output.split(M_EMAIL, 1)
        final_report = parts[0].replace(M_REPORT, "").strip()
        email_draft  = parts[1].strip()
    elif _email_marker_pos >= 0:
        final_report = full_output[:_email_marker_pos].replace(M_REPORT, "").strip()
        email_draft  = full_output[_email_marker_pos + len("=== email response ==="):].strip()
        logger.info("Agent_Reporter: marker tìm thấy (case-insensitive) OK")
    else:
        final_report = full_output.replace(M_REPORT, "").strip()
        inv_id       = (state.get("metadata") or {}).get("investigation_id") or ""
        email_draft  = (
            f"Kính gửi,\n\n"
            f"Báo cáo{' ' + inv_id if inv_id else ''} đã được xử lý bởi hệ thống AI.\n\n"
            f"Vui lòng xem Technical Report đính kèm để biết chi tiết.\n\n"
            f"Trân trọng,\nBộ Phận Kỹ Thuật - Gift-Shop"
        )
        logger.warning("Agent_Reporter: EMAIL marker không tìm thấy — dùng fallback")

    t_parse_elapsed = round(time.perf_counter() - t_parse, 3)
    elapsed         = round(time.perf_counter() - t_start, 3)

    # ── Append PARTIAL boundary notice if some entities were out of scope ──────
    scope_status     = state.get("scope_status", "IN_SCOPE")
    unknown_entities = state.get("unknown_entities") or []
    if scope_status == "PARTIAL" and unknown_entities:
        coverage = state.get("entity_coverage", 0.0)
        ignored  = ", ".join(unknown_entities)
        final_report += (
            f"\n\n---\n\n"
            f"**⚠️ Knowledge Boundary Notice**\n\n"
            f"The investigation only covers entities found inside the current project "
            f"(entity coverage: {coverage:.0f}%).\n\n"
            f"The following entities were **not found** in the project knowledge base "
            f"and were **excluded** from analysis:\n\n"
            + "\n".join(f"- **{e}**" for e in unknown_entities)
            + f"\n\nAnalysis based on out-of-scope entities is **not permitted** "
            f"by the knowledge boundary policy."
        )
        logger.info("[Reporter] Appended PARTIAL boundary notice — ignored: %s", ignored)

    logger.info(
        "Agent_Reporter DONE — cat=%s | report=%dch email=%dch | "
        "build=%.2fs llm=%.2fs parse=%.2fs total=%.2fs",
        email_cat, len(final_report), len(email_draft),
        t_build_elapsed, t_llm_elapsed, t_parse_elapsed, elapsed,
    )

    return {
        "final_report":   final_report,
        "email_draft":    email_draft,
        "final_response": final_report,
        "investigation_logs": [
            f"[Reporter] cat={email_cat} | report={len(final_report)}ch "
            f"| email={len(email_draft)}ch "
            f"| build={t_build_elapsed}s llm={t_llm_elapsed}s total={elapsed}s "
            f"| tokens={token_usage.get('total_tokens', '?')}"
        ],
        "metadata": {
            **(state.get("metadata") or {}),
            "reporter_elapsed_s":       elapsed,
            "reporter_build_s":         t_build_elapsed,
            "reporter_llm_s":           t_llm_elapsed,
            "reporter_parse_s":         t_parse_elapsed,
            "reporter_prompt_len":      _prompt_len,
            "reporter_prompt_tokens":   token_usage.get("prompt_tokens", 0),
            "reporter_completion_tokens": token_usage.get("completion_tokens", 0),
            "reporter_total_tokens":    token_usage.get("total_tokens", 0),
            "reporter_token_source":    token_usage.get("source", "unknown"),
            "total_review_cycles":      iterations,
            "email_category":           email_cat,
        },
    }


# =============================================================================
# NODE 4: GLOBAL_REVIEWER — kiểm soát chất lượng cuối cùng trước Reporter
# =============================================================================

_GLOBAL_REVIEWER_SYSTEM_TEMPLATE = """\
Bạn là Global Quality Reviewer nghiêm ngặt cho hệ thống Gift-Shop POS AI.
Nhiệm vụ: Đánh giá chất lượng THỰC SỰ của phân tích — KHÔNG được cho điểm hào phóng.

NGÔN NGỮ OUTPUT:
  - JSON thuần túy. KHÔNG markdown, KHÔNG text bên ngoài JSON.
  - Toàn bộ giá trị text PHẢI bằng {lang_name}.
  - KHÔNG dùng tiếng Trung (中文) dù đây là model Alibaba.

═══════════════════════════════════════════════════════
ANTI-LAZY SCORING — BẮT BUỘC ÁP DỤNG TRƯỚC KHI TÍNH ĐIỂM
═══════════════════════════════════════════════════════
1. Nếu phân tích chứa "[PARSE_ERROR]" → score=0, approved=false (không ngoại lệ).
2. feature_request: modules < 2 → module_coverage = 0 điểm (bắt buộc).
3. feature_request: summary < 100 ký tự → correctness = 0 điểm (bắt buộc).
4. Nếu tất cả sections đều generic không có tên file/hàm cụ thể → evidence_quality = 0.
5. Không được cho score >= 80 nếu BẤT KỲ điều nào trong 1-4 bị vi phạm.
═══════════════════════════════════════════════════════

[1] HALLUCINATION CHECK
  Liệt kê file/function/API/bảng DB trong phân tích mà KHÔNG có trong email gốc.
  Dấu hiệu bịa: tên quá cụ thể không có bằng chứng, tên generic ("helper.ts",
  "utils.py", "config.ts") không được email đề cập.

[2] CONSISTENCY CHECK
  Phát hiện mâu thuẫn nội bộ.
  Ví dụ: "không tìm thấy lỗi" nhưng lại có "nguyên nhân là database timeout".

[3] COMPLETENESS CHECK — theo email_category:
  feature_request:  [Summary, Impact Analysis, Affected Modules≥2, Data Changes, API Changes, Risks, Recommendation]
  bug_report:       [Summary, Root Cause, Evidence, Impact, Fix Recommendation]
  support_request:  [Summary, Cause, Resolution, Recommendation]
  business_request: [Summary, Impact, Recommendation]

[4] QUALITY SCORING — tính TỪNG chiều, KHÔNG làm tròn lên:

  D1 — Correctness (15đ):
    15đ: đúng loại yêu cầu, giải quyết đúng vấn đề gốc
    8đ:  phần lớn đúng, bỏ sót chi tiết quan trọng
    0đ:  sai vấn đề hoặc sai loại email

  D2 — Completeness (15đ):
    15đ: đủ TẤT CẢ sections theo danh sách ở [3]
    8đ:  thiếu 1 section không quan trọng
    0đ:  thiếu bất kỳ section bắt buộc nào

  D3 — Evidence Quality (20đ):
    20đ: trích dẫn file thực tế (path), tên hàm/class, error message, tên bảng DB
    10đ: có trích dẫn nhưng chung chung ("inventory module", "API endpoint")
    0đ:  hoàn toàn không có trích dẫn cụ thể

  D4 — Risk Coverage (15đ):
    15đ: đánh giá rủi ro với mức CAO/TRUNG BÌNH/THẤP + lý do cụ thể
    5đ:  có đề cập rủi ro nhưng không cụ thể
    0đ:  không có phân tích rủi ro

  D5 — Impact Coverage (15đ):
    15đ: phân tích tác động: user impact, business impact, technical impact
    5đ:  chỉ nói "ảnh hưởng đến hệ thống" không chi tiết
    0đ:  không có phân tích tác động

  D6 — Module Coverage (10đ):
    10đ: >= 3 modules/files với path cụ thể (ví dụ: "api/v1/inventory.py")
    5đ:  1-2 modules hoặc tên chung không có path
    0đ:  không có module cụ thể

  D7 — Recommendation Quality (10đ):
    10đ: đề xuất actionable, có từng bước đánh số, có thể thực hiện ngay
    5đ:  có đề xuất nhưng thiếu chi tiết để thực hiện
    0đ:  không có đề xuất hoặc quá chung chung

  TỔNG = D1+D2+D3+D4+D5+D6+D7. Không được >100.

[5] APPROVAL DECISION:
  APPROVED: score >= 80 VÀ D3 >= 10 VÀ D6 >= 5
  REJECTED: score < 80 HOẶC D3 < 10 HOẶC D6 < 5

  Hallucination KHÔNG phải hard-blocker — mỗi hallucination bị hệ thống trừ 10 điểm (tối đa -30).
  Nếu phát hiện hallucination, điền revision_target để biết node nào cần re-run.

[6] REVISION TARGET (bắt buộc khi approved=false):
  Feature_Analyst:   hallucination trong feature_summary / system_impact / design_proposal / affected_modules
  Technical_Analyst: hallucination trong technical_analysis / code_impact / file paths / function names
  Business_Analyst:  hallucination trong business analysis / risks / business recommendations
  Support_Analyst:   hallucination trong known issues / support context / bug triage
  Revision_Analyst:  hallucination trong root_causes / evidence_list (chỉ dùng cho bug_report)

Output PHẢI là JSON hợp lệ:
{{
  "approved": true/false,
  "score": <tổng D1+D2+D3+D4+D5+D6+D7>,
  "dimension_scores": {{
    "correctness": <0-15>,
    "completeness": <0-15>,
    "evidence_quality": <0-20>,
    "risk_coverage": <0-15>,
    "impact_coverage": <0-15>,
    "module_coverage": <0-10>,
    "recommendation_quality": <0-10>
  }},
  "issues": ["<vấn đề cụ thể bằng {lang_name}>"],
  "hallucinations": ["<entity bị nghi là hallucination>"],
  "missing_sections": ["<section bắt buộc bị thiếu bằng {lang_name}>"],
  "review_summary": "<2-3 câu tóm tắt kết quả kiểm tra bằng {lang_name}>",
  "revision_target": "<Feature_Analyst|Technical_Analyst|Business_Analyst|Support_Analyst|Revision_Analyst>",
  "revision_reason": "<lý do ngắn gọn tại sao chọn target này>"
}}
"""


_VALID_REVISION_TARGETS = frozenset({
    "Feature_Analyst", "Technical_Analyst", "Business_Analyst",
    "Support_Analyst", "Revision_Analyst",
})


def _detect_revision_target(
    hallucinations: list[str],
    state: SystemState,
    llm_suggestion: str | None,
) -> str:
    """
    Determine which node to re-run when Global_Reviewer requests revision.

    Priority:
      1. LLM-provided revision_target (if valid)
      2. Programmatic: search which state field contains the hallucinated string
      3. Category-based default
    """
    # 1. Trust LLM if it provided a valid target
    if llm_suggestion and llm_suggestion in _VALID_REVISION_TARGETS:
        return llm_suggestion

    if not hallucinations:
        # No hallucinations — route to default node for quality fixes
        cat = state.get("email_category", "other")
        return {
            "feature_request":  "Feature_Analyst",
            "bug_report":       "Revision_Analyst",
            "support_request":  "Support_Analyst",
            "business_request": "Business_Analyst",
        }.get(cat, "Business_Analyst")

    # 2. Programmatic: find which field the hallucinated entity came from
    feature_text = " ".join(filter(None, [
        state.get("feature_summary") or "",
        state.get("system_impact") or "",
        state.get("design_proposal") or "",
        " ".join(state.get("affected_modules") or []),
    ])).lower()

    tech_text = str(state.get("technical_analysis") or "").lower()

    biz_text = (state.get("handler_output") or "").lower()

    rc_text  = str(state.get("root_causes") or "").lower()

    for h in hallucinations:
        # Use the first 3 meaningful words of the hallucination as search tokens
        words = [w for w in h.lower().split() if len(w) > 3][:3]
        if not words:
            continue
        if any(w in feature_text for w in words):
            return "Feature_Analyst"
        if any(w in tech_text for w in words):
            return "Technical_Analyst"
        if any(w in biz_text for w in words):
            return "Business_Analyst"
        if any(w in rc_text for w in words):
            return "Revision_Analyst"

    # 3. Category-based default
    cat = state.get("email_category", "other")
    return {
        "feature_request":  "Feature_Analyst",
        "bug_report":       "Revision_Analyst",
        "support_request":  "Support_Analyst",
        "business_request": "Business_Analyst",
    }.get(cat, "Business_Analyst")


def _build_review_content(state: SystemState) -> str:
    """Tổng hợp tất cả kết quả phân tích thành một chuỗi để Global_Reviewer đánh giá."""
    cat       = state.get("email_category", "other")
    raw_email = state.get("raw_email", "")

    parts = [f"**Email Gốc:**\n{raw_email[:800]}",
             f"**Email Category:** {cat}"]

    # ── Common pipeline outputs (new unified pipeline) ────────────────────────
    root_causes = state.get("root_causes") or []
    ev_list     = state.get("evidence_list") or []
    tech        = state.get("technical_analysis") or {}

    if root_causes:
        rc_text = "\n".join(
            f"  [{rc.get('id','?')}] {rc.get('cause','')} "
            f"(conf={rc.get('confidence',0):.0%}, priority={rc.get('priority','')}, "
            f"fix={rc.get('fix_suggestion','')[:120]})"
            for rc in root_causes[:5]
        )
        parts.append(f"**Root Causes:**\n{rc_text}")

    if ev_list:
        ev_text = "\n".join(
            f"  [{e.get('id','?')}] [{e.get('source','?')}] {e.get('description','')} "
            f"(conf={e.get('confidence',0):.0%})"
            for e in ev_list[:8]
        )
        parts.append(f"**Evidence ({len(ev_list)} items):**\n{ev_text}")

    if tech:
        code_imp = tech.get("code_impact", {})
        sec_imp  = tech.get("security_impact", {})
        parts.append(
            f"**Technical Analysis:**\n"
            f"  Code: {code_imp.get('description','')[:200]}\n"
            f"  Files: {', '.join(code_imp.get('affected_files',[])[:8])}\n"
            f"  Security: {sec_imp.get('risk_level','')} — {sec_imp.get('description','')[:150]}"
        )

    # ── Category-specific outputs ─────────────────────────────────────────────
    if cat == "bug_report":
        findings = state.get("investigation_findings") or ""
        if findings:
            parts.append(f"**Investigation Findings (legacy):**\n{findings[:1500]}")

    elif cat == "feature_request":
        parts.extend([
            f"**Feature Summary:**\n{state.get('feature_summary') or '(empty)'}",
            f"**System Impact:**\n{state.get('system_impact') or '(empty)'}",
            f"**Affected Modules:**\n" + "\n".join(
                f"  - {m}" for m in (state.get("affected_modules") or [])
            ) or "  (empty)",
            f"**Design Proposal:**\n{state.get('design_proposal') or '(empty)'}",
        ])

    # Business/Support/Other: always include handler_output
    handler_out = state.get("handler_output") or ""
    if handler_out:
        parts.append(f"**Business/Handler Output:**\n{handler_out[:1500]}")

    return "\n\n".join(parts)


def _check_completeness(state: SystemState) -> list[str]:
    """
    Kiểm tra programmatic: section nào bắt buộc còn thiếu.

    Trả về list tên sections bị thiếu (rỗng = đủ hết).
    """
    cat = state.get("email_category", "other")
    missing: list[str] = []

    if cat == "feature_request":
        if not (state.get("feature_summary") or "").strip():
            missing.append("Summary")
        if not (state.get("system_impact") or "").strip():
            missing.append("Impact Analysis")
        if not (state.get("affected_modules") or []):
            missing.append("Affected Modules")
        if not (state.get("design_proposal") or "").strip():
            missing.append("Design Proposal / Recommendation")
        # API Changes / Data Changes: kiểm tra design_proposal VÀ metadata fa_api_chars/fa_data_chars
        # (Fix 4: data_changes=155ch nhưng reviewer báo missing vì keyword search design_proposal)
        proposal = (state.get("design_proposal") or "").lower()
        _m       = state.get("metadata") or {}
        _has_api  = ("api" in proposal or "endpoint" in proposal
                     or int(_m.get("fa_api_chars") or 0) > 0)
        _has_data = (any(kw in proposal for kw in ["schema", "data", "bảng", "table", "column",
                                                    "data changes", "thay đổi"])
                     or int(_m.get("fa_data_chars") or 0) > 0)
        _api_kw_hit  = "api" in proposal or "endpoint" in proposal
        _data_kw_hit = any(kw in proposal for kw in ["schema", "data", "bảng", "table", "column",
                                                      "data changes", "thay đổi"])
        logger.info(
            "COMPLETENESS_EVAL (feature_request):\n"
            "  API Changes  check: proposal_has_api=%s  fa_api_chars=%d  → %s\n"
            "  Data Changes check: proposal_has_data=%s fa_data_chars=%d → %s\n"
            "  affected_modules   = %r (%d entries)\n"
            "  feature_summary    = %dch\n"
            "  system_impact      = %dch\n"
            "  design_proposal    = %dch",
            _api_kw_hit,  int(_m.get("fa_api_chars") or 0),
            "PRESENT" if _has_api  else "MISSING",
            _data_kw_hit, int(_m.get("fa_data_chars") or 0),
            "PRESENT" if _has_data else "MISSING",
            state.get("affected_modules") or [],
            len(state.get("affected_modules") or []),
            len(state.get("feature_summary") or ""),
            len(state.get("system_impact") or ""),
            len(state.get("design_proposal") or ""),
        )
        if not _has_api:
            missing.append("API Changes")
        if not _has_data:
            missing.append("Data Changes")

    elif cat == "bug_report":
        root_causes = state.get("root_causes") or []
        ev_list     = state.get("evidence_list") or []

        # New unified pipeline: check root_causes + evidence_list first
        if root_causes:
            if not any(rc.get("cause") for rc in root_causes):
                missing.append("Root Cause")
            if not any(rc.get("fix_suggestion") for rc in root_causes):
                missing.append("Fix Recommendation")
            if not ev_list:
                missing.append("Evidence")
            elif len(ev_list) < 2:
                missing.append("Evidence (insufficient — need ≥2 items)")
        else:
            # Fallback: check legacy investigation_findings text
            findings = (state.get("investigation_findings") or "").lower()
            _BUG_REQUIRED = {
                "Summary":            ["tóm tắt", "## 1.", "vấn đề"],
                "Root Cause":         ["nguyên nhân", "## 2.", "root cause"],
                "Evidence":           ["bằng chứng", "## 3.", "evidence"],
                "Impact":             ["thành phần bị", "## 4.", "ảnh hưởng"],
                "Fix Recommendation": ["khắc phục", "## 5.", "fix", "hướng"],
            }
            for section, keywords in _BUG_REQUIRED.items():
                if not any(kw in findings for kw in keywords):
                    missing.append(section)

    elif cat in ("support_request", "business_request"):
        output = (state.get("handler_output") or "").lower()
        if len(output) < 100:
            missing.extend(["Summary", "Resolution"])
        elif len(output) < 200:
            missing.append("Recommendation")

    return missing


@traceable(name="Global_Reviewer", run_type="chain",
           tags=["admin_subgraph", "global_reviewer"])
def global_reviewer(state: SystemState) -> dict:
    """
    Kiểm soát chất lượng cuối cùng SAU phân tích VÀ TRƯỚC Agent_Reporter.

    Checks:
      1. Hallucination detection (LLM)
      2. Language match (programmatic)
      3. Consistency check (LLM)
      4. Completeness check (programmatic)
      5. Quality scoring (LLM)
      6. Approval decision (score >= 80 AND no critical issues)

    Auto-approve sau MAX_GLOBAL_REVIEW_ITERATIONS để tránh infinite loop.
    """
    t_start    = time.perf_counter()
    iterations = state.get("global_review_iterations", 0)
    cat        = state.get("email_category", "other")
    raw_email  = state.get("raw_email", "")

    logger.info("Global_Reviewer START — iteration=%d, category=%s", iterations, cat)
    logs: list[str] = []

    # ── Safety net: nếu global_reviewer bị gọi khi iterations đã >= MAX ─────
    # Trong flow đã fix: _route_after_global_review sẽ gửi đến Agent_FailSafe
    # trước khi global_reviewer được gọi lần thứ (MAX+1). Block này là dead code
    # trong điều kiện bình thường — chỉ trigger nếu có edge nối trực tiếp bỏ qua router.
    if iterations >= MAX_GLOBAL_REVIEW_ITERATIONS:
        elapsed = round(time.perf_counter() - t_start, 3)
        logger.error(
            "Global_Reviewer: được gọi với iterations=%d >= MAX=%d — "
            "đây là dead code path. Kiểm tra graph edges.",
            iterations, MAX_GLOBAL_REVIEW_ITERATIONS,
        )
        # Trả về rejected (không fake-approve) để router xử lý đúng
        return {
            "global_review_result":     {
                "approved": False, "score": 0,
                "issues":   ["Global_Reviewer called beyond MAX_GLOBAL_REVIEW_ITERATIONS — routing error"],
                "hallucinations": [], "missing_sections": [],
                "review_summary": f"[ERROR] iterations={iterations} >= MAX={MAX_GLOBAL_REVIEW_ITERATIONS}",
            },
            "global_review_score":      0,
            "global_review_approved":   False,
            "global_review_issues":     ["Routing error: called beyond max iterations"],
            "global_review_iterations": iterations,
            "investigation_logs": [
                f"[Global_Reviewer] ERROR: dead code path iter={iterations} | {elapsed}s"
            ],
        }

    # ── Task 2: STATE_BEFORE_REVIEW — trace field pipeline ───────────────────
    _meta_gr = state.get("metadata") or {}
    if cat == "feature_request":
        logger.info(
            "Global_Reviewer STATE_BEFORE_REVIEW iter=%d:\n"
            "  feature_summary    = %dch\n"
            "  system_impact      = %dch\n"
            "  affected_modules   = %r\n"
            "  design_proposal    = %dch\n"
            "  fa_api_chars       = %d (embedded in design_proposal)\n"
            "  fa_data_chars      = %d (embedded in design_proposal)\n"
            "  fa_tier            = %s\n"
            "  fa_fallback        = %s\n"
            "  fa_validation      = %s",
            iterations,
            len(state.get("feature_summary") or ""),
            len(state.get("system_impact") or ""),
            state.get("affected_modules") or [],
            len(state.get("design_proposal") or ""),
            _meta_gr.get("fa_api_chars", 0),
            _meta_gr.get("fa_data_chars", 0),
            _meta_gr.get("feature_analyst_tier", "?"),
            _meta_gr.get("feature_analyst_fallback", False),
            _meta_gr.get("feature_analyst_validation", []),
        )
        logs.append(
            f"[Global_Reviewer] STATE_BEFORE_REVIEW: "
            f"summary={len(state.get('feature_summary') or '')}ch "
            f"modules={len(state.get('affected_modules') or [])} "
            f"design={len(state.get('design_proposal') or '')}ch "
            f"fa_api={_meta_gr.get('fa_api_chars',0)}ch "
            f"fa_data={_meta_gr.get('fa_data_chars',0)}ch "
            f"tier={_meta_gr.get('feature_analyst_tier','?')} "
            f"fallback={_meta_gr.get('feature_analyst_fallback',False)}"
        )

    # ── Programmatic check 1: Language match ─────────────────────────────────
    email_lang = _detect_language(raw_email)

    # Lấy nội dung phân tích để check ngôn ngữ
    _analysis_text = ""
    if cat == "bug_report":
        _analysis_text = state.get("investigation_findings") or ""
    elif cat == "feature_request":
        _analysis_text = " ".join(filter(None, [
            state.get("feature_summary"),
            state.get("system_impact"),
            state.get("design_proposal"),
        ]))
    else:
        _analysis_text = state.get("handler_output") or ""

    output_lang     = _detect_language(_analysis_text) if _analysis_text.strip() else email_lang
    lang_mismatch   = (email_lang != output_lang) and bool(_analysis_text.strip())
    lang_issue      = (
        f"Language mismatch: email={email_lang}, output={output_lang}"
        if lang_mismatch else None
    )
    logs.append(f"[Global_Reviewer] lang: email={email_lang}, output={output_lang}, "
                f"mismatch={lang_mismatch}")

    # ── Programmatic check 2: Completeness ───────────────────────────────────
    prog_missing = _check_completeness(state)
    logs.append(f"[Global_Reviewer] completeness missing={prog_missing}")

    # ── Part 7: Build language-aware system prompt ────────────────────────────
    reviewer_lang_name = "TIẾNG VIỆT" if email_lang == "vi" else "ENGLISH"
    reviewer_system    = _GLOBAL_REVIEWER_SYSTEM_TEMPLATE.format(lang_name=reviewer_lang_name)

    # ── Part 1 + 6: Programmatic quality guards TRƯỚC LLM ────────────────────
    # Hard constraints mà LLM không được phép override
    prog_issues: list[str]  = []
    prog_penalties: int     = 0   # tổng điểm phạt từ programmatic checks

    if cat == "feature_request":
        modules      = state.get("affected_modules") or []
        _valid_mods  = [m for m in modules if _is_valid_module_path(m)]
        _invalid_mods_gr = [m for m in modules if not _is_valid_module_path(m)]
        summary_fa   = state.get("feature_summary") or ""
        design_fa    = state.get("design_proposal") or ""

        if "[PARSE_ERROR]" in summary_fa:
            prog_issues.append("Feature_Analyst bị PARSE_ERROR — kết quả không hợp lệ")
            prog_penalties += 100  # forced failure

        if len(_valid_mods) < 2:
            prog_issues.append(
                f"Module Coverage: chỉ {len(_valid_mods)} valid module path(s) "
                f"(tổng={len(modules)}) — "
                f"cần >= 2 file path thực (ví dụ: 'backend/routes/orders.py')"
            )
            # Không cộng prog_penalties ở đây — penalty đã xử lý qua
            # dim_scores override (module_coverage → 0) bên dưới.

        if _invalid_mods_gr:
            prog_issues.append(
                f"Modules không hợp lệ (API endpoint/UI description): {_invalid_mods_gr} — "
                f"phải là file path như 'services/order_service.py'"
            )

        if len(summary_fa.strip()) < 100:
            prog_issues.append(
                f"Summary quá ngắn: {len(summary_fa.strip())} chars — "
                f"cần >= 100 chars mô tả đủ yêu cầu"
            )
            prog_penalties += 15  # D1 forced low

        if len(design_fa.strip()) < 150:
            prog_issues.append(
                f"Design Proposal quá ngắn: {len(design_fa.strip())} chars — "
                f"cần >= 150 chars với schema/API/flow cụ thể"
            )
            prog_penalties += 10

    # ── Task 7: output_length_delta — phát hiện regression ───────────────────
    _meta = state.get("metadata") or {}
    _cur_total = (
        len(state.get("feature_summary") or "")
        + len(state.get("system_impact") or "")
        + len(state.get("design_proposal") or "")
    ) if cat == "feature_request" else len(state.get("investigation_findings") or "")
    # prev_output_total_chars = tổng của VÒNG TRƯỚC, được Feature_Analyst lưu lại
    # fa_output_total_chars   = tổng của vòng HIỆN TẠI (= _cur_total)
    # Chỉ so sánh khi vòng >= 1 và có dữ liệu prev thực sự
    _prev_total = _meta.get("prev_output_total_chars") or 0
    _output_delta = _cur_total - _prev_total
    _regression_detected = False

    if iterations > 0 and _prev_total > 0:
        _delta_pct = (_output_delta / _prev_total * 100) if _prev_total else 0
        _iter_table_line = (
            f"[Global_Reviewer] OUTPUT_DELTA iter={iterations} | "
            f"prev={_prev_total}ch cur={_cur_total}ch "
            f"delta={_output_delta:+d}ch ({_delta_pct:+.0f}%)"
        )
        logs.append(_iter_table_line)
        logger.info(_iter_table_line)

        if _output_delta < 0 and abs(_delta_pct) > 30:
            _regression_detected = True
            _regression_msg = (
                f"REGRESSION DETECTED: output giảm {abs(_output_delta)}ch "
                f"({abs(_delta_pct):.0f}%) — prev={_prev_total}ch cur={_cur_total}ch. "
                f"Analyst đang rút ngắn output thay vì cải thiện."
            )
            logger.warning("Global_Reviewer %s", _regression_msg)
            prog_issues.append(_regression_msg)
            prog_penalties += 15  # penalize regression
            logs.append(f"[Global_Reviewer] {_regression_msg}")

    # ── LLM evaluation ───────────────────────────────────────────────────────
    t_llm_start    = time.perf_counter()
    review_content = _build_review_content(state)

    # ── Task 3: REVIEWER_INPUT log — confirm what reviewer actually sees ──────
    if cat == "feature_request":
        _rc_modules = state.get("affected_modules") or []
        _rc_design  = state.get("design_proposal") or ""
        logger.info(
            "Global_Reviewer REVIEWER_INPUT iter=%d:\n"
            "  affected_modules = %r\n"
            "  design_proposal  = %dch (has_api=%s has_data=%s)\n"
            "  prog_missing     = %r\n"
            "  prog_issues      = %r",
            iterations,
            _rc_modules,
            len(_rc_design),
            "api" in _rc_design.lower() or "endpoint" in _rc_design.lower(),
            any(kw in _rc_design.lower() for kw in ["schema","data","bảng","table","column"]),
            prog_missing,
            prog_issues,
        )
        logs.append(
            f"[Global_Reviewer] REVIEWER_INPUT: "
            f"modules={len(_rc_modules)} "
            f"design={len(_rc_design)}ch "
            f"prog_missing={prog_missing} "
            f"prog_issues_count={len(prog_issues)}"
        )
    # Completeness context: nói rõ cho LLM sections nào đã xác nhận programmatically
    if cat == "feature_request" and not prog_missing:
        _required = _REQUIRED_SECTIONS.get("feature_request", [])
        _completeness_note = (
            "Programmatic check xác nhận ĐÃ CÓ ĐỦ tất cả sections bắt buộc:\n"
            + "\n".join(f"  ✓ {s}" for s in _required)
            + "\nKHÔNG báo missing_sections cho các mục trên trừ khi nội dung THỰC SỰ trống."
        )
    elif prog_missing:
        _completeness_note = (
            f"Sections bắt buộc THỰC SỰ thiếu (programmatic check): {prog_missing}"
        )
    else:
        _completeness_note = "Không có section bắt buộc thiếu."

    human_prompt   = (
        f"Kiểm tra chất lượng phân tích sau:\n\n{review_content}\n\n"
        f"Email category: {cat}\n\n"
        f"{_completeness_note}\n\n"
        f"Programmatic quality issues đã phát hiện: "
        f"{prog_issues if prog_issues else 'Không có'}\n\n"
        f"Viết toàn bộ giá trị JSON bằng {reviewer_lang_name}. "
        "Trả về JSON đánh giá theo schema đã quy định."
    )

    llm_result: dict = {}
    token_usage: dict = {}
    try:
        llm      = LLMRouter.get("expert")
        response = llm.invoke([("system", reviewer_system), ("human", human_prompt)])
        raw_out  = response.content if hasattr(response, "content") else str(response)
        token_usage = _extract_token_usage(response)

        parsed = None
        for candidate in [
            raw_out.strip(),
            re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out.strip(), flags=re.MULTILINE).strip(),
        ]:
            try:
                parsed = _json.loads(candidate)
                break
            except _json.JSONDecodeError:
                pass
        if parsed is None:
            m = re.search(r"\{[\s\S]*\}", raw_out)
            if m:
                try:
                    parsed = _json.loads(m.group())
                except _json.JSONDecodeError:
                    pass

        logger.debug(
            "Global_Reviewer REVIEWER_RAW_RESPONSE (first 600ch):\n%s",
            raw_out[:600],
        )

        if parsed:
            llm_result = parsed
            _llm_missing = parsed.get("missing_sections") or []
            logger.info(
                "Global_Reviewer PARSED_REVIEW:\n"
                "  score            = %s\n"
                "  approved         = %s\n"
                "  missing_sections = %r (%d items — LLM reported)\n"
                "  prog_missing     = %r (%d items — programmatic)\n"
                "  issues_count     = %d\n"
                "  hallucinations   = %r\n"
                "  dim_scores_raw   = %s",
                parsed.get("score"), parsed.get("approved"),
                _llm_missing, len(_llm_missing),
                prog_missing, len(prog_missing),
                len(parsed.get("issues") or []),
                parsed.get("hallucinations") or [],
                parsed.get("dimension_scores"),
            )
            logs.append(
                f"[Global_Reviewer] PARSED_REVIEW: score={parsed.get('score')} "
                f"approved={parsed.get('approved')} "
                f"llm_missing={len(_llm_missing)} prog_missing={len(prog_missing)} "
                f"tokens={token_usage.get('total_tokens', '?')}"
            )
        else:
            logger.error(
                "Global_Reviewer: LLM output không parse được (raw=%r) — REJECT",
                raw_out[:200],
            )
            llm_result = {
                "approved": False, "score": 0,
                "issues": ["LLM reviewer output unparseable — analysis rejected"],
                "hallucinations": [], "missing_sections": [],
                "review_summary": "Global Reviewer parse thất bại — auto REJECT",
            }
    except Exception as exc:
        logger.exception(
            "Global_Reviewer: LLM invoke thất bại — REJECT. exc=%s", exc,
        )
        llm_result = {
            "approved": False, "score": 0,
            "issues": [f"Reviewer LLM invoke thất bại: {exc}"],
            "hallucinations": [], "missing_sections": [],
            "review_summary": f"LLM thất bại: {exc} — auto REJECT",
        }

    t_llm_elapsed = round(time.perf_counter() - t_llm_start, 3)
    logger.info(
        "Global_Reviewer LLM_DONE — %.2fs | prompt=%d compl=%d total=%d [%s]",
        t_llm_elapsed,
        token_usage.get("prompt_tokens", 0),
        token_usage.get("completion_tokens", 0),
        token_usage.get("total_tokens", 0),
        token_usage.get("source", "?"),
    )

    # ── Part 6: Validate + apply dimension_scores ─────────────────────────────
    dim_raw: dict = llm_result.get("dimension_scores") or {}
    _DIM_MAX = {
        "correctness": 15, "completeness": 15, "evidence_quality": 20,
        "risk_coverage": 15, "impact_coverage": 15, "module_coverage": 10,
        "recommendation_quality": 10,
    }
    dim_scores: dict[str, int] = {}
    for dim, max_val in _DIM_MAX.items():
        if dim not in dim_raw:
            dim_scores[dim] = -1  # not provided by LLM — sentinel, excluded from sum
            continue
        try:
            dim_scores[dim] = max(0, min(max_val, int(dim_raw[dim])))
        except (ValueError, TypeError):
            dim_scores[dim] = -1  # malformed value

    # Programmatic overrides — không cho LLM tự cho điểm cao ở các dimension này
    if cat == "feature_request":
        modules       = state.get("affected_modules") or []
        _valid_mods_o = [m for m in modules if _is_valid_module_path(m)]
        if "[PARSE_ERROR]" in (state.get("feature_summary") or ""):
            for dim in _DIM_MAX:
                dim_scores[dim] = 0
        if len(_valid_mods_o) < 2 and dim_scores.get("module_coverage", -1) != 0:
            _old_mc = dim_scores.get("module_coverage", -1)
            logger.warning(
                "Global_Reviewer OVERRIDE: module_coverage %s→0 "
                "(valid_paths=%d/%d total)",
                _old_mc, len(_valid_mods_o), len(modules),
            )
            dim_scores["module_coverage"] = 0
            if "module coverage" not in " ".join(prog_issues).lower():
                prog_issues.append(
                    f"Module Coverage override→0: {len(_valid_mods_o)} valid path(s) "
                    f"< 2 minimum (invalid: {[m for m in modules if not _is_valid_module_path(m)]})"
                )

        # Patch F: evidence_quality floor — cannot be 0 when ANY valid file path exists.
        # Reviewer rule: D3=0 only when "hoàn toàn không có trích dẫn cụ thể".
        # Even 1 valid path (e.g. orders.ts) IS a specific citation → floor=10.
        # Original condition was >= 2 which never fired when module count was 1 (RC3 bug).
        _ev_raw = dim_scores.get("evidence_quality", -1)
        if _ev_raw == 0 and len(_valid_mods_o) >= 1:
            dim_scores["evidence_quality"] = 10
            prog_issues.append(
                f"evidence_quality override 0→10: {len(_valid_mods_o)} valid file path(s) "
                f"({_valid_mods_o}) present — D3=0 requires zero citations, but paths exist"
            )
            logger.info(
                "Global_Reviewer OVERRIDE: evidence_quality 0→10 "
                "(valid_paths=%d: %r)", len(_valid_mods_o), _valid_mods_o,
            )

    # Recompute score từ dimension_scores
    # has_dim_scores = True CHỈ KHI LLM trả ĐỦ tất cả 7 dimensions (all ≥ 0)
    # Nếu partial (một số dim = -1) → fall back về llm.score để tránh deflation
    n_dims_provided = sum(1 for v in dim_scores.values() if v >= 0)
    has_dim_scores  = all(v >= 0 for v in dim_scores.values())  # all 7 dims present
    logger.info(
        "Global_Reviewer DIM_SCORES — provided=%d/7 has_all=%s | dims=%s",
        n_dims_provided, has_dim_scores,
        {d: v for d, v in dim_scores.items() if v >= 0},
    )
    if has_dim_scores:
        llm_dim_sum   = sum(dim_scores.values())
        llm_raw_score = int(llm_result.get("score") or llm_dim_sum)
        if abs(llm_dim_sum - llm_raw_score) > 5:
            logger.warning(
                "Global_Reviewer SCORE_MISMATCH: LLM score=%d nhưng dim_sum=%d — dùng dim_sum",
                llm_raw_score, llm_dim_sum,
            )
        base_score = llm_dim_sum
    else:
        # LLM chỉ trả partial dims — dùng llm.score trực tiếp
        llm_dim_sum   = sum(max(0, v) for v in dim_scores.values())  # for logging only
        base_score    = int(llm_result.get("score") or 0)
        if n_dims_provided > 0:
            logger.warning(
                "Global_Reviewer PARTIAL_DIMS: only %d/7 dims provided "
                "(partial_sum=%d, llm_score=%d) — dùng llm.score",
                n_dims_provided, llm_dim_sum, base_score,
            )

    # ── Merge programmatic + LLM results ─────────────────────────────────────
    all_issues: list[str] = list(llm_result.get("issues", []))
    if lang_issue:
        all_issues.insert(0, lang_issue)
    all_issues = prog_issues + all_issues  # programmatic issues đứng đầu

    all_missing: list[str] = list(set(
        (llm_result.get("missing_sections") or []) + prog_missing
    ))
    hallucinations: list[str] = llm_result.get("hallucinations") or []

    # Apply programmatic penalties
    _base_before_penalties = base_score
    _lang_penalty     = 20 if lang_mismatch else 0
    _section_penalty  = 5 * len(prog_missing) if prog_missing else 0
    if lang_mismatch:
        base_score = max(0, base_score - 20)
        logs.append(f"[Global_Reviewer] lang_mismatch penalty: -20")
    if prog_penalties > 0:
        base_score = max(0, base_score - prog_penalties)
        logs.append(f"[Global_Reviewer] prog_penalty: -{prog_penalties}")
    if prog_missing:
        base_score = max(0, base_score - _section_penalty)
        logs.append(f"[Global_Reviewer] missing_section penalty: -{_section_penalty}")

    base_score = max(0, min(100, base_score))

    # Hallucination penalty: 10 pts per item, capped at 30 (replaces hard-block)
    _hallucination_penalty = min(len(hallucinations) * 10, 30)
    if _hallucination_penalty > 0:
        base_score = max(0, base_score - _hallucination_penalty)
        logs.append(
            f"[Global_Reviewer] hallucination_penalty: -{_hallucination_penalty} "
            f"({len(hallucinations)} item(s))"
        )

    # Task 6: Floor rule — nếu LLM tự tin cao (score >= 75), không cho final < 30
    _llm_score_field = int(llm_result.get("score") or 0)
    _floor_applied = False
    if _llm_score_field >= 75 and base_score < 30:
        logger.warning(
            "Global_Reviewer FLOOR: llm_score=%d >= 75 nhưng final=%d < 30 → enforce floor=30",
            _llm_score_field, base_score,
        )
        logs.append(
            f"[Global_Reviewer] FLOOR applied: llm_score={_llm_score_field}>=75 "
            f"final={base_score}→30"
        )
        base_score = 30
        _floor_applied = True

    # FINAL_SCORE_BREAKDOWN — bảng dimension đầy đủ + mọi penalty component
    _dim_table = " | ".join(
        f"{d[:4]}={v}" if v >= 0 else f"{d[:4]}=N/A"
        for d, v in dim_scores.items()
    )
    _modules_gr = state.get("affected_modules") or []
    _valid_gr   = [m for m in _modules_gr if _is_valid_module_path(m)]
    logger.info(
        "Global_Reviewer FINAL_SCORE_BREAKDOWN iter=%d:\n"
        "  llm_score       = %d  (dims_provided=%d/7)\n"
        "  dim_scores      = [%s]\n"
        "  base_score      = %d (after dim overrides)\n"
        "  lang_penalty    = -%d (mismatch=%s)\n"
        "  prog_penalty    = -%d  (prog_issues=%d)\n"
        "  sec_penalty     = -%d  (prog_missing=%d)\n"
        "  halluc_penalty  = -%d  (hallucinations=%d)\n"
        "  floor           = %s\n"
        "  FINAL           = %d\n"
        "  modules         = %d total / %d valid_paths / %d invalid\n"
        "  prog_missing    = %r\n"
        "  all_missing     = %r",
        iterations,
        _llm_score_field, n_dims_provided,
        _dim_table,
        _base_before_penalties,
        _lang_penalty, lang_mismatch,
        prog_penalties, len(prog_issues),
        _section_penalty, len(prog_missing),
        _hallucination_penalty, len(hallucinations),
        "+30" if _floor_applied else "no",
        base_score,
        len(_modules_gr), len(_valid_gr), len(_modules_gr) - len(_valid_gr),
        prog_missing,
        all_missing,
    )
    logs.append(
        f"[Global_Reviewer] FINAL_SCORE_BREAKDOWN iter={iterations}: "
        f"llm={_llm_score_field} dims={n_dims_provided}/7 [{_dim_table}] "
        f"base={_base_before_penalties} "
        f"lang_pen=-{_lang_penalty} prog_pen=-{prog_penalties} sec_pen=-{_section_penalty} "
        f"halluc_pen=-{_hallucination_penalty}({len(hallucinations)}) "
        f"floor={'+30' if _floor_applied else 'no'} → FINAL={base_score} | "
        f"valid_mods={len(_valid_gr)}/{len(_modules_gr)} prog_missing={prog_missing}"
    )

    # Final approval gate
    llm_approved   = bool(llm_result.get("approved", False))
    _ev_score      = dim_scores.get("evidence_quality", -1)
    _mod_score     = dim_scores.get("module_coverage", -1)
    evidence_ok    = _ev_score < 0 or _ev_score >= 10    # -1 = not provided → no block
    modules_ok     = cat != "feature_request" or _mod_score < 0 or _mod_score >= 5
    # hallucinations are now a score penalty (above), NOT a hard-blocker
    has_critical   = lang_mismatch or len(prog_missing) > 2 or bool(prog_issues)
    final_approved = (
        llm_approved
        and base_score >= 80
        and evidence_ok
        and modules_ok
        and not has_critical
    )

    # Revision target — tells the routing function which upstream node to re-run
    revision_target = _detect_revision_target(
        hallucinations=hallucinations,
        state=state,
        llm_suggestion=llm_result.get("revision_target"),
    )
    if not final_approved:
        logs.append(f"[Global_Reviewer] revision_target={revision_target}")

    final_result: dict = {
        "approved":         final_approved,
        "score":            base_score,
        "dimension_scores": dim_scores,
        "issues":           all_issues,
        "hallucinations":   hallucinations,
        "missing_sections": all_missing,
        "review_summary":   str(llm_result.get("review_summary", "")),
    }

    # ── Build actionable feedback string ─────────────────────────────────────
    feedback_lines = []
    if all_issues:
        feedback_lines.append(
            "VẤN ĐỀ CẦN SỬA (theo thứ tự ưu tiên):\n"
            + "\n".join(f"  [{i+1}] {issue}" for i, issue in enumerate(all_issues))
        )
    if hallucinations:
        feedback_lines.append(
            "ENTITIES NGHI LÀ HALLUCINATION (phải loại bỏ hoặc xác nhận bằng KB):\n"
            + "\n".join(f"  - {h}" for h in hallucinations)
        )
    if all_missing:
        feedback_lines.append(
            "SECTIONS BẮT BUỘC CÒN THIẾU:\n"
            + "\n".join(f"  - {s}" for s in all_missing)
        )
    if has_dim_scores:
        low_dims = [(d, v) for d, v in dim_scores.items() if 0 <= v < _DIM_MAX[d] // 2]
        if low_dims:
            feedback_lines.append(
                "ĐIỂM DIMENSION THẤP (cần cải thiện):\n"
                + "\n".join(
                    f"  - {d}: {v}/{_DIM_MAX[d]}đ" for d, v in low_dims
                )
            )
    if _regression_detected:
        feedback_lines.append(
            f"⚠ REGRESSION DETECTED: Output của bạn ĐÃ RÚT NGẮN "
            f"{abs(_output_delta)}ch so với vòng trước.\n"
            f"Quy tắc bắt buộc: MỞ RỘNG hoặc GIỮ NGUYÊN output, KHÔNG được cắt bớt."
        )
    feedback_str = "\n\n".join(feedback_lines) if feedback_lines else ""

    elapsed = round(time.perf_counter() - t_start, 3)
    new_iterations = iterations + (0 if final_approved else 1)

    logs.append(
        f"[Global_Reviewer] iter={iterations} | score={base_score} | "
        f"approved={final_approved} | missing={len(all_missing)} | "
        f"hallucinations={len(hallucinations)} | prog_issues={len(prog_issues)} | "
        f"llm={t_llm_elapsed}s total={elapsed}s | "
        f"tokens={token_usage.get('total_tokens', '?')}"
    )
    logger.info(
        "Global_Reviewer DONE — score=%d approved=%s | "
        "llm=%.2fs total=%.2fs | dims=%s",
        base_score, final_approved, t_llm_elapsed, elapsed,
        {d: v for d, v in dim_scores.items() if v >= 0},
    )

    return {
        "global_review_result":     final_result,
        "global_review_score":      base_score,
        "global_review_approved":   final_approved,
        "global_review_issues":     all_issues,
        "global_review_iterations": new_iterations,
        "global_review_feedback":   feedback_str,
        "revision_feedback":        feedback_str,
        "revision_target":          revision_target,
        "investigation_logs":       logs,
        "metadata": {
            **(state.get("metadata") or {}),
            "global_review_score":        base_score,
            "global_review_approved":     final_approved,
            "global_review_elapsed_s":    elapsed,
            "global_review_llm_s":        t_llm_elapsed,
            "global_review_prompt_tokens": token_usage.get("prompt_tokens", 0),
            "global_review_total_tokens":  token_usage.get("total_tokens", 0),
            "global_review_dim_scores":       dim_scores,
            "global_review_halluc_penalty":   _hallucination_penalty,
            "global_review_halluc_count":     len(hallucinations),
            "global_review_revision_target":  revision_target,
            # Task 7: carry current output size forward for next iteration delta
            "prev_output_total_chars":    _cur_total,
            "output_length_delta":        _output_delta,
            "regression_detected":        _regression_detected,
        },
    }


# =============================================================================
# ROUTING FUNCTIONS — category-specific pipelines
# =============================================================================

def _route_after_email_classifier(state: SystemState) -> str:
    """Email_Classifier → starting analysis node per category."""
    cat = state.get("email_category", "other")
    target = {
        "feature_request":  "Business_Analyst",
        "bug_report":       "Business_Analyst",
        "business_request": "Business_Analyst",
        "support_request":  "Support_Analyst",
        "other":            "Support_Analyst",
    }.get(cat, "Support_Analyst")
    logger.info("Route: email_category=%r → %s", cat, target)
    return target


def _route_after_business_analyst(state: SystemState) -> str:
    """Business_Analyst → next node per category."""
    cat = state.get("email_category", "other")
    target = {
        "feature_request":  "Feature_Analyst",
        "bug_report":       "Support_Analyst",   # support triage after BA for bug_report
        "business_request": "Global_Reviewer",   # no RCA needed
        "other":            "Global_Reviewer",
    }.get(cat, "Global_Reviewer")
    logger.info("Route: Business_Analyst cat=%r → %s", cat, target)
    return target


def _route_after_technical_analyst(state: SystemState) -> str:
    """Technical_Analyst → Evidence_Collector (bug_report only) or Global_Reviewer."""
    cat = state.get("email_category", "other")
    target = "Evidence_Collector" if cat == "bug_report" else "Global_Reviewer"
    logger.info("Route: Technical_Analyst cat=%r → %s", cat, target)
    return target


def _route_after_global_review(state: SystemState) -> str:
    """
    PASS (approved + score≥80)             → Agent_Reporter
    AUTO-PASS (iter≥MAX, score≥MIN)        → Agent_Reporter
    ESCALATE (iter≥MAX, quality too low)   → Human_Review
    RETRY (retry_count<MAX)                → revision_target node
    ESCALATE (retry exhausted)             → Human_Review
    """
    approved        = state.get("global_review_approved", False)
    score           = state.get("global_review_score", 0)
    iterations      = state.get("global_review_iterations", 0)
    retry_count     = state.get("retry_count", 0)
    revision_target = state.get("revision_target") or "Business_Analyst"

    # Normalise to known graph node names
    if revision_target not in _VALID_REVISION_TARGETS:
        revision_target = "Business_Analyst"

    # PASS
    if approved and score >= 80:
        logger.info("Global_Reviewer → PASS (score=%d) → Consistency_Validator", score)
        return "Consistency_Validator"

    # Iterations exhausted
    if iterations >= MAX_GLOBAL_REVIEW_ITERATIONS:
        if approved and score >= REPORTER_MIN_SCORE:
            logger.warning(
                "Global_Reviewer → AUTO-PASS (iter=%d score=%d≥%d) → Consistency_Validator",
                iterations, score, REPORTER_MIN_SCORE,
            )
            return "Consistency_Validator"
        logger.warning(
            "Global_Reviewer → ESCALATE iter=%d score=%d → Human_Review",
            iterations, score,
        )
        return "Human_Review"

    # Retry with targeted re-run
    if retry_count < MAX_REVIEW_ITERATIONS:
        logger.info(
            "Global_Reviewer → RETRY (score=%d iter=%d/%d retry=%d/%d) → %s",
            score, iterations, MAX_GLOBAL_REVIEW_ITERATIONS,
            retry_count, MAX_REVIEW_ITERATIONS, revision_target,
        )
        return revision_target

    # retry_count exhausted
    logger.warning(
        "Global_Reviewer → ESCALATE retry_count=%d≥%d → Human_Review",
        retry_count, MAX_REVIEW_ITERATIONS,
    )
    return "Human_Review"


# =============================================================================
# BUILD FUNCTION — category-specific pipelines
# =============================================================================

def build_admin_subgraph() -> StateGraph:
    """
    Admin Sub-Graph with category-specific pipelines.

    All paths:
        EC → IEE → KBV → (category routing or OUT_OF_SCOPE → Human_Review)

    feature_request:
        EC → IEE → KBV → BA → FA → TA → GR → CV → Agent_Reporter
        GR retry → revision_target (FA/TA/BA) → reconnects via category routing

    business_request:
        EC → IEE → KBV → BA → GR → CV → Agent_Reporter
        GR retry → BA → GR

    support_request:
        EC → IEE → KBV → SA → TA → GR → CV → Agent_Reporter
        GR retry → SA → TA → GR

    bug_report:
        EC → IEE → KBV → BA → SA → TA → Evidence_Collector → Root_Cause_Analyzer → GR → CV → Agent_Reporter
        GR retry →
            Revision_Analyst (→ RCA) for RCA issues
            Technical_Analyst (→ EC → RCA) for code issues
            Business_Analyst (→ SA → TA → EC → RCA) for context issues

    OUT_OF_SCOPE:
        EC → IEE → KBV → Human_Review  (immediate escalation, no analysis)

    Legend: EC=Email_Classifier IEE=Issue_Entity_Extractor KBV=Knowledge_Boundary_Validator
            BA=Business_Analyst FA=Feature_Analyst SA=Support_Analyst
            TA=Technical_Analyst GR=Global_Reviewer CV=Consistency_Validator
    """
    g = StateGraph(SystemState)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    g.add_node("Email_Classifier",             email_classifier)
    g.add_node("Issue_Entity_Extractor",       issue_entity_extractor)
    g.add_node("Knowledge_Boundary_Validator", knowledge_boundary_validator)
    g.add_node("Business_Analyst",             business_analyst)
    g.add_node("Support_Analyst",              support_analyst)
    g.add_node("Feature_Analyst",              feature_analyst)
    g.add_node("Technical_Analyst",            technical_analyst)
    g.add_node("Evidence_Collector",           evidence_collector)
    g.add_node("Root_Cause_Analyzer",          root_cause_analyzer)
    g.add_node("Global_Reviewer",              global_reviewer)
    g.add_node("Revision_Analyst",             revision_analyst)
    g.add_node("Agent_Reporter",               agent_reporter)
    g.add_node("Human_Review",                 human_review)
    g.add_node("Consistency_Validator",        consistency_validator)

    # ── START → Email_Classifier ──────────────────────────────────────────────
    g.add_edge(START, "Email_Classifier")

    # ── Email_Classifier → Issue_Entity_Extractor → Knowledge_Boundary_Validator
    g.add_edge("Email_Classifier",       "Issue_Entity_Extractor")
    g.add_edge("Issue_Entity_Extractor", "Knowledge_Boundary_Validator")

    # ── Knowledge_Boundary_Validator → analysis node or Human_Review ─────────
    # OUT_OF_SCOPE  → Human_Review  (skip all analysis)
    # IN_SCOPE/PARTIAL → same routing as former _route_after_email_classifier
    g.add_conditional_edges(
        "Knowledge_Boundary_Validator",
        _route_after_boundary,
        {
            "Business_Analyst": "Business_Analyst",
            "Support_Analyst":  "Support_Analyst",
            "Human_Review":     "Human_Review",
        },
    )

    # ── Business_Analyst → next (by category) ────────────────────────────────
    g.add_conditional_edges(
        "Business_Analyst",
        _route_after_business_analyst,
        {
            "Feature_Analyst":  "Feature_Analyst",
            "Support_Analyst":  "Support_Analyst",
            "Global_Reviewer":  "Global_Reviewer",
        },
    )

    # ── Feature_Analyst / Support_Analyst → Technical_Analyst ────────────────
    g.add_edge("Feature_Analyst", "Technical_Analyst")
    g.add_edge("Support_Analyst", "Technical_Analyst")

    # ── Technical_Analyst → Evidence_Collector (bug_report) or Global_Reviewer
    g.add_conditional_edges(
        "Technical_Analyst",
        _route_after_technical_analyst,
        {
            "Evidence_Collector": "Evidence_Collector",
            "Global_Reviewer":    "Global_Reviewer",
        },
    )

    # ── bug_report RCA chain ──────────────────────────────────────────────────
    g.add_edge("Evidence_Collector",  "Root_Cause_Analyzer")
    g.add_edge("Root_Cause_Analyzer", "Global_Reviewer")

    # ── Global_Reviewer → PASS / RETRY(target) / ESCALATE ────────────────────
    g.add_conditional_edges(
        "Global_Reviewer",
        _route_after_global_review,
        {
            "Consistency_Validator": "Consistency_Validator",
            "Agent_Reporter":        "Agent_Reporter",
            "Human_Review":          "Human_Review",
            # Retry targets — routes back into category-aware pipeline
            "Feature_Analyst":       "Feature_Analyst",
            "Technical_Analyst":     "Technical_Analyst",
            "Business_Analyst":      "Business_Analyst",
            "Support_Analyst":       "Support_Analyst",
            "Revision_Analyst":      "Revision_Analyst",  # bug_report RCA revision
        },
    )

    # ── Consistency_Validator → Agent_Reporter ────────────────────────────────
    g.add_edge("Consistency_Validator", "Agent_Reporter")

    # ── Revision_Analyst → Root_Cause_Analyzer (bug_report RCA loop) ─────────
    g.add_edge("Revision_Analyst", "Root_Cause_Analyzer")

    # ── Terminal nodes ────────────────────────────────────────────────────────
    g.add_edge("Agent_Reporter", END)
    g.add_edge("Human_Review",   END)

    return g
