"""
agents/state.py — Định nghĩa trạng thái tập trung của các LangGraph workflow.

AgentState  (legacy): Dùng trong workflow.py đơn lẻ (chat_graph) — giữ nguyên.
SystemState (mới):    Dùng trong Multi-Agent Orchestrator System.
                      Là superset của AgentState — tương thích hoàn toàn.

Vòng đời field trong SystemState:
  request_type        → caller set trước khi invoke; hoặc Request_Classifier suy diễn
  raw_email           → input chung (user message hoặc admin email body)
  payload             → metadata gốc của request (from, subject, session_id, ...)

  [User Branch]
  category, search_keywords → Request_Intake agent
  context, final_response   → RAG_* expert agents
  guardrail_passed          → Guardrails_Response node

  [Admin Branch]
  investigation_findings    → Agent_Investigator (LLM phân tích + RAG)
  investigation_logs        → tích lũy qua mọi iteration (operator.add reducer)
  review_status             → Agent_Reviewer (PENDING | PASS | REVISION_NEEDED)
  review_iterations         → số lần reviewer yêu cầu làm lại (max = 2)
  final_report, email_draft → Agent_Reporter
"""

import operator
from typing import Annotated, Literal, Optional, TypedDict

# ── Category labels (dùng cho cả AgentState lẫn SystemState) ─────────────────
Category = Literal["error", "database", "new_feature", "general"]

# ── New type aliases cho orchestrator ────────────────────────────────────────
RequestType  = Literal["USER_CHAT", "ADMIN_EMAIL"]
ReviewStatus = Literal["PENDING", "PASS", "REVISION_NEEDED"]

# ── Email category — phân loại email Admin trước khi phân tích ───────────────
EmailCategory = Literal[
    "feature_request",   # Yêu cầu tính năng mới
    "bug_report",        # Báo cáo lỗi / RCA
    "support_request",   # Yêu cầu hỗ trợ / hướng dẫn
    "business_request",  # Yêu cầu nghiệp vụ / quy trình
    "other",             # Không thuộc các loại trên
]


# ── Global Reviewer output schema ─────────────────────────────────────────────
class ReviewResult(TypedDict, total=False):
    """JSON schema cho Global_Reviewer output."""
    approved:         bool
    score:            int          # 0-100
    issues:           list[str]    # vấn đề phát hiện
    hallucinations:   list[str]    # entities bị nghi là hallucination
    missing_sections: list[str]    # sections bắt buộc bị thiếu
    review_summary:   str          # tóm tắt 1-2 câu


# =============================================================================
# LEGACY STATE — dùng bởi workflow.py / chat_graph
# =============================================================================

class AgentState(TypedDict, total=False):
    """State chảy qua single-graph workflow (IntakeNode → ExpertNode)."""

    raw_email:       str
    category:        Optional[Category]
    search_keywords: list[str]
    context:         Optional[str]
    final_response:  Optional[str]
    error_message:   Optional[str]
    metadata:        Optional[dict]


# =============================================================================
# SYSTEM STATE — dùng bởi orchestrator_graph + cả hai sub-graphs
# =============================================================================

class SystemState(TypedDict, total=False):
    """
    Unified state cho Multi-Agent Orchestrator System.

    Input (set bởi caller trước khi invoke orchestrator):
        request_type  : "USER_CHAT" hoặc "ADMIN_EMAIL"
                        Nếu không set, Request_Classifier suy diễn từ nội dung.
        raw_email     : nội dung text (câu hỏi user hoặc body email admin)
        payload       : metadata bổ sung (sender, subject, session_id, ...)

    User Branch fields (USER_CHAT):
        category          : phân loại yêu cầu (error/database/new_feature/general)
        search_keywords   : từ khóa RAG trích xuất bởi Request_Intake
        context           : ngữ cảnh từ Vector DB
        final_response    : câu trả lời cuối cùng cho user
        guardrail_passed  : True nếu response trong phạm vi nghiệp vụ
        guardrail_reason  : lý do từ chối (nếu guardrail_passed = False)

    Admin Branch fields (ADMIN_EMAIL):
        investigation_findings    : kết quả phân tích của Investigator
        investigation_tools_used  : danh sách tools đã gọi
        investigation_logs        : nhật ký tích lũy (append-only via operator.add)
        review_status             : kết quả kiểm định (PENDING | PASS | REVISION_NEEDED)
        review_feedback           : phản hồi chi tiết từ Reviewer (nếu REVISION_NEEDED)
        review_iterations         : số lần revision đã yêu cầu (tự động PASS khi >= 2)
        final_report              : báo cáo kỹ thuật chi tiết
        email_draft               : bản thảo email phản hồi Admin

    Shared:
        error_message : exception gần nhất (không dừng graph)
        metadata      : diagnostics (model, elapsed_s, ...)
    """

    # ── Orchestrator / shared input ───────────────────────────────────────────
    request_type:  RequestType
    raw_email:     str
    payload:       Optional[dict]

    # ── User Branch ───────────────────────────────────────────────────────────
    category:          Optional[Category]
    search_keywords:   list[str]
    context:           Optional[str]
    final_response:    Optional[str]
    guardrail_passed:  bool
    guardrail_reason:  Optional[str]

    # ── Admin Branch — phân loại email ───────────────────────────────────────
    email_category:           Optional[EmailCategory]
    email_category_confidence: Optional[str]   # "high" | "medium" | "low"

    # ── Admin Branch — Bug Report (RCA) path ──────────────────────────────────
    investigation_findings:   Optional[str]
    investigation_tools_used: list[str]
    investigation_logs:       Annotated[list[str], operator.add]
    review_status:            ReviewStatus
    review_feedback:          Optional[str]
    review_iterations:        int

    # ── Admin Branch — Feature Request path ───────────────────────────────────
    feature_summary:          Optional[str]   # Tóm tắt yêu cầu tính năng
    system_impact:            Optional[str]   # Phân tích tác động hệ thống
    affected_modules:         list[str]       # Danh sách module bị ảnh hưởng
    design_proposal:          Optional[str]   # Đề xuất thiết kế kỹ thuật

    # ── Admin Branch — Support / Business / Other path ────────────────────────
    handler_output:           Optional[str]   # Kết quả từ handler nodes

    # ── Admin Branch — chung (mọi path) ──────────────────────────────────────
    final_report:             Optional[str]
    email_draft:              Optional[str]

    # ── Global Reviewer ───────────────────────────────────────────────────────
    global_review_result:     Optional[dict]   # ReviewResult JSON
    global_review_score:      Optional[int]    # 0-100
    global_review_approved:   Optional[bool]
    global_review_issues:     list[str]
    global_review_iterations: int
    global_review_feedback:   Optional[str]    # feedback trả về cho analysis nodes

    # ── Unified Investigation Pipeline (new nodes: Technical_Analyst →
    #    Evidence_Collector → Root_Cause_Analyzer → Revision_Analyst / Human_Review)
    # Only fields strictly required by the new pipeline nodes (Rule 7).
    # ─────────────────────────────────────────────────────────────────────────
    technical_analysis:       Optional[dict]      # Technical_Analyst output dict
    evidence_list:            list[dict]           # Evidence_Collector: [{id,source,description,confidence,type}]
    evidence_count:           int                  # len(evidence_list)
    root_causes:              list[dict]           # Root_Cause_Analyzer: [{id,cause,confidence,fix_suggestion,priority}]
    root_cause_confidence:    float                # overall confidence 0.0-1.0
    revision_feedback:        Optional[str]        # Global_Reviewer → Revision_Analyst detailed feedback
    retry_count:              int                  # Revision_Analyst increments; routing reads this
    human_review_package:     Optional[dict]       # Human_Review escalation package
    revision_target:          Optional[str]        # Global_Reviewer → which node to re-run on retry

    # ── Knowledge Boundary Validator ─────────────────────────────────────────
    scope_status:       Optional[str]    # "IN_SCOPE" | "PARTIAL" | "OUT_OF_SCOPE"
    entity_coverage:    Optional[float]  # 0.0-100.0 — % of email entities found in project KB
    known_entities:     list[str]        # entities matched in project catalog
    unknown_entities:   list[str]        # entities NOT found in project catalog
    boundary_report:    Optional[dict]   # full structured boundary check result

    # ── Repository Mapping (technical gate — downstream of boundary check) ────
    repository_mapping:   Optional[str]    # "FOUND" | "PARTIAL" | "NOT_FOUND"
    system_exists:        Optional[bool]   # True if primary system found in catalog
    mapping_confidence:   Optional[float]  # 0.0-1.0
    boundary_reason:      Optional[str]    # explanation for mapping decision

    # ── Issue Entity Extraction ───────────────────────────────────────────────
    issue_entities:       Optional[dict]   # {system, business_object, tracking_number, ...}
    entity_query_terms:   list[str]        # flattened entity terms for KB queries

    # ── Consistency Validation ────────────────────────────────────────────────
    consistency_report:   Optional[dict]   # {passed, contradictions, details}

    # ── Shared diagnostics ────────────────────────────────────────────────────
    error_message:  Optional[str]
    metadata:       Optional[dict]
