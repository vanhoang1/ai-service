"""
graphs.py — Compiled LangGraph Graphs được expose cho LangGraph Studio / Server.

Biến được export (referenced in langgraph.json):

    orchestrator_graph : ★ MAIN — Multi-Agent Orchestrator
                         Input : {
                           "request_type": "USER_CHAT" | "ADMIN_EMAIL",
                           "raw_email": "nội dung yêu cầu / email",
                         }

                         START
                           │
                           ▼
                     Request_Classifier
                           │
                     ┌─────┴──────────────────────────┐
                     ▼                                 ▼
               USER_CHAT                         ADMIN_EMAIL
                     │                                 │
               user_subgraph                   admin_subgraph
             Request_Intake                   Email_Classifier
                   │                                   │
            [category route]               Business_Analyst / Feature_Analyst
             RAG_*_Expert                  Technical_Analyst / Evidence_Collector
                   │                       Root_Cause_Analyzer → Global_Reviewer
          Guardrails_Response                  PASS / RETRY / ESCALATE
                   │                                   │
                  END                                END

    investigation_graph : Hub-and-Spoke Investigation Platform
                          Input : {
                            "raw_email": "nội dung email / yêu cầu điều tra",
                          }

                          START
                            │
                            ▼
                Investigation_Coordinator  ← Planning phase
                  [classify | extract entities | RetrievalPlan (KB single-pass)]
                  [KnowledgePackage → build | boundary check | schedule agents]
                            │
                     ┌──────┼────────────────────┐
                     ▼      ▼                    ▼
              Business_  Support_          Technical_
              Analyst    Analyst           Analyst
                     │      │                    │
                     └──────┴────────────────────┘
                            │  (back-edge → Coordinator)
                            ▼
                Investigation_Coordinator  ← Dispatch phase
                  [validate contract | merge output | evaluate quality]
                  [→ Evidence_Collector | Root_Cause_Analyzer | retry | escalate]
                            │
                     ┌──────┴──────────────┐
                     ▼                     ▼
             Evidence_Collector    [retry agent if unknown
                     │              claims > threshold]
                     ▼
             Root_Cause_Analyzer
                     │
                     ▼
             Investigation_Coordinator  ← Validate phase
                     │
              ┌──────┴──────────────┐
              ▼                     ▼
        APPROVED                NEEDS_HUMAN
              │                     │
        Global_Reviewer       Human_Review
              │                     │
           Reporter                 │
              └──────────┬──────────┘
                         ▼
                      Evaluator   ← Read-only; writes to evaluation.db
                         │
                        END

    ingestion_graph : Knowledge ingestion pipeline
                      Input : {"file_path": "/path/to/file.md",
                               "collection": "business|source_code",
                               "triggered_by": "manual"}

                      START → prepare → [FAIL: END] → ingest → END

Chạy trực tiếp với LangGraph CLI:
    pip install "langgraph-cli[inmem]"
    langgraph dev                        # Studio mode — mở https://smith.langchain.com/studio
    langgraph build --tag gift-shop-ai   # Build Docker image
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

# Load .env TRƯỚC mọi import LangChain / LLMRouter
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

# Đảm bảo thư mục gốc trong sys.path để import root-level modules
_ROOT = str(Path(__file__).parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from typing import TypedDict
from langgraph.graph import END, START, StateGraph

logger = logging.getLogger("graphs")


# =============================================================================
# GRAPH 1: ORCHESTRATOR (Multi-Agent System)
# Central Orchestrator + user_subgraph + admin_subgraph
# =============================================================================

from orchestrator import orchestrator_graph                          # noqa: E402
from agents.investigation_graph import investigation_graph           # noqa: E402


# =============================================================================
# GRAPH 2: INGESTION PIPELINE
# StateGraph tuyến tính: prepare → ingest (hoặc kết thúc sớm nếu validate lỗi)
# =============================================================================

class IngestionState(TypedDict, total=False):
    """
    State cho ingestion pipeline.

    Input fields (người dùng cung cấp):
        file_path    : Đường dẫn tuyệt đối đến file cần nạp
        collection   : "business" hoặc "source_code"
        triggered_by : "manual" | "watcher" | "scheduler"

    Processing fields (tự điền trong pipeline):
        source_type            : "Markdown_File" | "PDF_File" | "Source_Code" | "Text_File"
        execution_mode         : "Manual_Trigger" | "Watcher_Event" | "Scheduled_Cron"
        raw_chars              : Số ký tự thô trước khi làm sạch
        garbage_chars_removed  : Số ký tự rác bị loại bỏ

    Output fields:
        vectors_deleted  : Số vector cũ đã xóa
        chunks_created   : Số chunk mới đã tạo
        duration_seconds : Tổng thời gian xử lý
        status           : "success" | "failed" | "prepared"
        error            : Mô tả lỗi (nếu status == "failed")
        cleaned_text     : Văn bản đã làm sạch (internal, không hiển thị lớn)
    """
    # Input
    file_path:    str
    collection:   str
    triggered_by: str
    # Processing
    source_type:            str
    execution_mode:         str
    raw_chars:              int
    garbage_chars_removed:  int
    cleaned_text:           Optional[str]
    # Output
    vectors_deleted:  int
    chunks_created:   int
    duration_seconds: float
    status:           str
    error:            Optional[str]


# ── Node 1: Validate + Read + Clean ─────────────────────────────────────────

def _ingestion_prepare(state: IngestionState) -> dict:
    """
    Validate file_path, infer source_type & execution_mode,
    đọc nội dung file và áp dụng text cleaning pipeline.
    Kết quả ghi vào state: source_type, execution_mode, raw_chars,
    garbage_chars_removed, cleaned_text, status.
    """
    # Lazy import tránh load toàn bộ data_pipeline khi import graphs.py
    from data_pipeline import (
        _infer_source_type,
        _infer_execution_mode,
        clean_and_validate_text,
    )

    file_path    = state.get("file_path", "").strip()
    collection   = state.get("collection", "business")
    triggered_by = state.get("triggered_by", "manual")

    if not file_path:
        return {"status": "failed", "error": "Thiếu file_path trong input state"}

    path = Path(file_path)
    if not path.is_file():
        return {"status": "failed", "error": f"File không tồn tại: {file_path}"}
    if path.suffix.lower() not in {".txt", ".md", ".pdf", ".py", ".js", ".ts", ".sql"}:
        return {"status": "failed", "error": f"Định dạng không hỗ trợ: {path.suffix}"}

    source_type = _infer_source_type(path)
    exec_mode   = _infer_execution_mode(triggered_by)

    cleaned_text: Optional[str] = None
    raw_chars       = 0
    garbage_removed = 0

    if path.suffix.lower() != ".pdf":
        raw_text: Optional[str] = None
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                raw_text = path.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue

        if raw_text is None:
            return {"status": "failed", "error": f"Không decode được file: {file_path}"}

        raw_chars    = len(raw_text)
        cleaned_text = clean_and_validate_text(raw_text)

        if not cleaned_text:
            return {
                "status": "failed",
                "error": "Nội dung file rỗng sau khi lọc boilerplate — kiểm tra file_path",
            }

        garbage_removed = max(0, raw_chars - len(cleaned_text))

    logger.info(
        "[PREPARE] %s | src=%s | mode=%s | raw=%d → clean=%d | garbage=%d",
        path.name, source_type, exec_mode,
        raw_chars, len(cleaned_text or ""), garbage_removed,
    )

    return {
        "source_type":           source_type,
        "execution_mode":        exec_mode,
        "raw_chars":             raw_chars,
        "garbage_chars_removed": garbage_removed,
        "cleaned_text":          cleaned_text,
        "status":                "prepared",
    }


# ── Conditional router sau prepare ──────────────────────────────────────────

def _route_after_prepare(state: IngestionState) -> str:
    """Nếu prepare thất bại → kết thúc ngay, không gọi ingest."""
    if state.get("status") == "prepared":
        return "ingest"
    return "__end__"


# ── Node 2: Delete old vectors + Embed + Store ──────────────────────────────

def _ingestion_ingest(state: IngestionState) -> dict:
    """
    Gọi _trace_process_file() — bao gồm:
      1. Delete old vectors  (@traceable pipeline/delete_vectors → LangSmith)
      2. Embed + store chunks (@traceable pipeline/embed_and_store → LangSmith)
    Parent run được tagged: pipeline/process_file, tags=["data_pipeline"]
    """
    from data_pipeline import _trace_process_file, _get_pipeline_kb  # noqa: F401

    file_path    = state.get("file_path", "")
    collection   = state.get("collection", "business")
    source_type  = state.get("source_type", "Text_File")
    exec_mode    = state.get("execution_mode", "Manual_Trigger")

    try:
        summary = _trace_process_file(
            file_path=file_path,
            collection=collection,
            action="INSERT_NEW",
            source_type=source_type,
            execution_mode=exec_mode,
            raw_chars=state.get("raw_chars", 0),
            garbage_chars_removed=state.get("garbage_chars_removed", 0),
            cleaned_text=state.get("cleaned_text"),
            extra_metadata={
                "source_url":   file_path,
                "ingested_by":  "ingestion_graph",
                "triggered_by": state.get("triggered_by", "manual"),
            },
        )
        logger.info(
            "[INGEST] %s | +%d chunks / -%d vectors | %.2fs | status=%s",
            Path(file_path).name,
            summary["chunks_created"],
            summary["old_vectors_deleted"],
            summary["duration_seconds"],
            summary["status"],
        )
        return {
            "vectors_deleted":  summary["old_vectors_deleted"],
            "chunks_created":   summary["chunks_created"],
            "duration_seconds": summary["duration_seconds"],
            "status":           summary["status"],
            "error":            None,
        }

    except Exception as exc:
        logger.error("[INGEST] Thất bại: %s", exc, exc_info=True)
        return {"status": "failed", "error": str(exc)}


# ── Build & compile ingestion graph ─────────────────────────────────────────

def _build_ingestion_graph():
    g = StateGraph(IngestionState)

    g.add_node("prepare", _ingestion_prepare)
    g.add_node("ingest",  _ingestion_ingest)

    g.add_edge(START, "prepare")
    g.add_conditional_edges(
        "prepare",
        _route_after_prepare,
        {"ingest": "ingest", "__end__": END},
    )
    g.add_edge("ingest", END)

    compiled = g.compile()
    logger.info("ingestion_graph compiled OK")
    return compiled


ingestion_graph = _build_ingestion_graph()
