"""
workspace_manager.py — D:\\Work Operational Workspace Manager.

Quản lý thư mục làm việc D:\\Work với 2 sub-folder:
  mail_in/   — Nhận email giả lập (.json hoặc .txt) từ Admin
  mail_out/  — Xuất kết quả điều tra (báo cáo + email draft)

File Watcher:
  Giám sát mail_in/ bằng Watchdog. Khi phát hiện file mới:
    1. Đọc và parse nội dung email
    2. Gọi orchestrator → admin_subgraph (Investigator → Reviewer → Reporter)
    3. Ghi kết quả vào mail_out/{timestamp}_{name}_result.json

Input formats:
  JSON: {"subject": "...", "from": "...", "body": "...", "priority": "HIGH"}
  TXT:  plain email text (toàn bộ nội dung = raw_email)

Output format (mail_out/*.json):
  {
    "email_id":          "EML-20260612-A3F91C2B",
    "investigation_id":  "INV-20260612-7D4E8F1A",
    "incident_id":       "INC-20260612-2B9C5E7D",
    "source_file":       "...",
    "mail_out_file":     "...",
    "received_at":       "ISO-8601",
    "processed_at":      "ISO-8601",
    "email":             {"subject": "...", "sender": "...", "priority": "...", "body": "..."},
    "classification":    {"request_type": "...", "email_category": "...", "category_confidence": "..."},
    "investigation_logs": [...],
    "technical_report":  "...",
    "email_draft":       "...",
    "review":            {"status": "...", "iterations": int, "score": int, "approved": bool},
    "timing":            {"feature_analyst_elapsed_s": float, ...}
  }

FastAPI router: /workspace/*
  GET  /workspace/status     → trạng thái watcher + số file đang chờ
  GET  /workspace/results    → danh sách kết quả trong mail_out/
  POST /workspace/submit     → nộp email giả lập qua HTTP (không cần file)
"""

import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import APIRouter

load_dotenv(Path(__file__).parent / ".env")

logger = logging.getLogger("workspace_manager")

# ── Paths — đọc từ env, fallback về D:\Work ──────────────────────────────────
WORK_DIR    = Path(os.getenv("WORK_DIR",  r"D:\Work"))

# ── Incident ID prefix theo email category ────────────────────────────────────
_INCIDENT_PREFIX: dict[str, str] = {
    "bug_report":      "INC",
    "error_report":    "INC",
    "feature_request": "RFP",
    "support_request": "SRQ",
    "business_request":"BIZ",
    "general":         "GEN",
}
MAIL_IN     = WORK_DIR / "mail_in"
MAIL_OUT    = WORK_DIR / "mail_out"

# Đuôi file được chấp nhận trong mail_in
ACCEPTED_EXTENSIONS = {".json", ".txt"}


# =============================================================================
# WORKSPACE INITIALISATION
# =============================================================================

def ensure_workspace() -> None:
    """Tạo cây thư mục D:\\Work nếu chưa tồn tại."""
    for d in (WORK_DIR, MAIL_IN, MAIL_OUT):
        d.mkdir(parents=True, exist_ok=True)
    logger.info("Workspace ready: %s", WORK_DIR)


# =============================================================================
# EMAIL PARSER
# =============================================================================

def _parse_email_file(path: Path) -> tuple[str, dict]:
    """
    Đọc và parse file email từ mail_in.
    Returns: (raw_email_body, payload_metadata)
    """
    text = path.read_text(encoding="utf-8", errors="replace").strip()

    if path.suffix.lower() == ".json":
        try:
            data = json.loads(text)
            body    = data.get("body") or data.get("content") or data.get("email") or text
            payload = {
                "source_file": path.name,
                "from":        data.get("from", ""),
                "subject":     data.get("subject", ""),
                "priority":    data.get("priority", "NORMAL"),
            }
            return str(body), payload
        except json.JSONDecodeError:
            pass  # fall through to plain text

    # Plain text — entire file content is the email body
    return text, {"source_file": path.name}


# =============================================================================
# RESULT WRITER
# =============================================================================

def _strip(v: object) -> str:
    """Strip surrounding quotes and unescape \\n from JSON string values."""
    s = str(v) if v is not None else ""
    return s.strip('"').replace("\\n", "\n")


def _write_result(source_path: Path, result: dict, received_at: str) -> Path:
    """
    Ghi kết quả điều tra vào mail_out/ dưới dạng JSON.
    Schema mới (backward compatible): thêm email_id, investigation_id, incident_id,
    email block, classification block, review block, timing block.
    Returns: path của file kết quả đã ghi.
    """
    now      = datetime.now()
    ts       = now.strftime("%Y%m%d_%H%M%S")
    date_slug= now.strftime("%Y%m%d")
    stem     = source_path.stem[:40]
    out_name = f"{ts}_{stem}_result.json"
    out_path = MAIL_OUT / out_name

    # ── Generate unique IDs ───────────────────────────────────────────────────
    email_id         = f"EML-{date_slug}-{uuid.uuid4().hex[:8].upper()}"
    investigation_id = f"INV-{date_slug}-{uuid.uuid4().hex[:8].upper()}"
    category         = result.get("email_category") or ""
    prefix           = _INCIDENT_PREFIX.get(category, "BIZ")
    incident_id      = f"{prefix}-{date_slug}-{uuid.uuid4().hex[:8].upper()}"

    # ── Email metadata (from state.payload or fallback) ───────────────────────
    payload    = result.get("payload") or {}
    email_data = {
        "subject":  _strip(payload.get("subject", "")),
        "sender":   _strip(payload.get("from", "")),
        "priority": _strip(payload.get("priority", "NORMAL")),
        "body":     _strip(result.get("raw_email", "")),
    }

    # ── Classification ────────────────────────────────────────────────────────
    classification = {
        "request_type":        result.get("request_type", "ADMIN_EMAIL"),
        "email_category":      category,
        "category_confidence": result.get("email_category_confidence") or "",
    }

    # ── QA / Review ───────────────────────────────────────────────────────────
    meta   = result.get("metadata") or {}
    review = {
        "status":      result.get("review_status", ""),
        "iterations":  result.get("review_iterations", 0),
        "score":       meta.get("global_review_score"),
        "approved":    meta.get("global_review_approved"),
    }

    # ── Timing ────────────────────────────────────────────────────────────────
    timing = {k: v for k, v in meta.items() if k.endswith("_elapsed_s")}

    output = {
        # ── Identity ──────────────────────────────────────────────────────────
        "email_id":          email_id,
        "investigation_id":  investigation_id,
        "incident_id":       incident_id,

        # ── Origin ────────────────────────────────────────────────────────────
        "source_file":       source_path.name,
        "mail_out_file":     out_name,
        "received_at":       received_at,
        "processed_at":      now.isoformat(),

        # ── Email content ─────────────────────────────────────────────────────
        "email":             email_data,

        # ── Classification ────────────────────────────────────────────────────
        "classification":    classification,

        # ── Investigation output ──────────────────────────────────────────────
        "investigation_logs":    result.get("investigation_logs", []),
        "technical_report":      result.get("final_report", ""),
        "email_draft":           result.get("email_draft", ""),
        "human_review_package":  result.get("human_review_package"),
        "investigation_status":  (
            (result.get("human_review_package") or {}).get("investigation_status")
            or ("COMPLETED" if meta.get("global_review_approved") else None)
        ),

        # ── QA ────────────────────────────────────────────────────────────────
        "review":            review,

        # ── Timing ────────────────────────────────────────────────────────────
        "timing":            timing,

        # ── Knowledge Boundary ────────────────────────────────────────────────
        "scope_status":      result.get("scope_status"),
        "entity_coverage":   result.get("entity_coverage"),
        "known_entities":    result.get("known_entities", []),
        "unknown_entities":  result.get("unknown_entities", []),
        "boundary_report":   result.get("boundary_report"),

        # ── Legacy fields (backward compat cho code cũ đang đọc) ──────────────
        "request_type":      result.get("request_type", "ADMIN_EMAIL"),
        "review_status":     result.get("review_status", ""),
        "review_iterations": result.get("review_iterations", 0),
        "metadata":          meta,
    }

    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "Result written → %s  [%s | %s | %s]",
        out_name, email_id, investigation_id, incident_id,
    )

    # ── Persist to InvestigationDB ────────────────────────────────────────────
    try:
        from investigation_db import upsert as _db_upsert, init_db as _db_init
        _db_init()
        _db_upsert(output)
    except Exception as exc:
        logger.warning("InvestigationDB write skipped: %s", exc)

    return out_path


# =============================================================================
# WORKFLOW TRACKER HELPERS — emitting events to WorkflowTracker
# =============================================================================

def _tracker_emit_intake(tracker, run_id: str, body_len: int) -> None:
    if not (tracker and run_id):
        return
    tracker.node_start(run_id, "intake", "Reading email content")
    tracker.node_done(run_id, "intake", f"Parsed {body_len} chars")


def _tracker_emit_classify(tracker, run_id: str) -> None:
    if not (tracker and run_id):
        return
    tracker.node_start(run_id, "classify", "Determining request type")
    tracker.node_done(run_id, "classify", "Classified → ADMIN_EMAIL")


def _tracker_finish_investigation(tracker, run_id: str, result: dict) -> None:
    if not (tracker and run_id):
        return
    logs = result.get("investigation_logs") or []
    log_summary = f"{len(logs)} investigation log entries"
    tracker.node_progress(run_id, "investigate", "Build Prompt",    "completed")
    tracker.node_progress(run_id, "investigate", "Call LLM",        "completed",
                          "LLM generation completed")
    tracker.node_progress(run_id, "investigate", "Validate Output", "completed")
    tracker.node_done(run_id, "investigate",
                      f"Investigation done · {log_summary}")


def _tracker_emit_retrieve(tracker, run_id: str, result: dict) -> None:
    if not (tracker and run_id):
        return
    tracker.node_start(run_id, "retrieve", "Aggregating retrieved context")
    meta = result.get("metadata") or {}
    timing_keys = [k for k in meta if k.endswith("_elapsed_s")]
    timing_info = " · ".join(f"{k}: {meta[k]:.1f}s" for k in timing_keys[:3])
    tracker.node_done(run_id, "retrieve", timing_info or "Context aggregated")


def _tracker_emit_review(tracker, run_id: str, result: dict) -> None:
    if not (tracker and run_id):
        return
    status     = result.get("review_status", "")
    iterations = result.get("review_iterations", 0)
    tracker.node_start(run_id, "review", "QA review by Agent_Reviewer")
    tracker.node_done(run_id, "review",
                      f"Review: {status or 'APPROVED'} · {iterations} iteration(s)")


# =============================================================================
# WORKSPACE MANAGER (File Watcher + Processor)
# =============================================================================

class WorkspaceManager:
    """
    Giám sát mail_in/, xử lý email qua admin_subgraph, ghi kết quả vào mail_out/.

    Thread-safe: file watcher chạy trên thread riêng biệt.
    """

    def __init__(self) -> None:
        self._observer: Optional[object] = None
        self._running   = False
        self._stats     = {
            "received":  0,
            "processed": 0,
            "errors":    0,
            "started_at": None,
        }
        self._lock = threading.Lock()

    # ── Public lifecycle ──────────────────────────────────────────────────────

    def start(self) -> None:
        """Khởi động workspace + file watcher."""
        ensure_workspace()
        self._stats["started_at"] = datetime.now().isoformat()
        self._start_watcher()
        self._running = True
        logger.info("WorkspaceManager STARTED — watching %s", MAIL_IN)

    def stop(self) -> None:
        """Dừng file watcher."""
        self._running = False
        if self._observer:
            try:
                self._observer.stop()
                self._observer.join(timeout=5)
            except Exception:
                pass
        logger.info("WorkspaceManager STOPPED")

    def get_status(self) -> dict:
        """Trả về trạng thái hiện tại."""
        with self._lock:
            pending = len(list(MAIL_IN.glob("*"))) if MAIL_IN.exists() else 0
            results = len(list(MAIL_OUT.glob("*.json"))) if MAIL_OUT.exists() else 0
            return {
                "running":    self._running,
                "started_at": self._stats["started_at"],
                "mail_in":    str(MAIL_IN),
                "mail_out":   str(MAIL_OUT),
                "pending_files":  pending,
                "result_files":   results,
                "received":   self._stats["received"],
                "processed":  self._stats["processed"],
                "errors":     self._stats["errors"],
            }

    def _process_submit(self, body: str, run_id: Optional[str] = None, **kwargs) -> None:
        """
        Xử lý email gửi trực tiếp — chạy trong background thread.
        Dùng run_id đã được tạo trước đó (bởi workspace_submit endpoint).
        """
        try:
            from workflow_tracker import get_tracker
            tracker = get_tracker() if run_id else None
        except Exception:
            tracker = None

        received_at = datetime.now().isoformat()
        logger.info("[WORKFLOW] _process_submit start — run_id=%s chars=%d", run_id, len(body))

        try:
            _tracker_emit_intake(tracker, run_id, len(body))
            _tracker_emit_classify(tracker, run_id)

            if tracker and run_id:
                tracker.node_start(run_id, "investigate", "Khởi động AI investigation…")
                tracker.node_progress(run_id, "investigate", "Load Context", "running",
                                      "Loading business context from knowledge base")
                tracker.node_progress(run_id, "investigate", "Search VectorDB", "running",
                                      "Searching VectorDB for relevant documents")

            from orchestrator import run_admin_investigation
            result = run_admin_investigation(body, **kwargs)

            if tracker and run_id:
                _tracker_finish_investigation(tracker, run_id, result)
                _tracker_emit_retrieve(tracker, run_id, result)
                _tracker_emit_review(tracker, run_id, result)

            fake_path = Path(f"http_submit_{datetime.now().strftime('%H%M%S')}.txt")
            _write_result(fake_path, result, received_at)

            if tracker and run_id:
                tracker.node_start(run_id, "report", "Generating final report and email draft")
                tracker.node_done(run_id, "report",
                                  f"Report: {len(result.get('final_report') or '')} chars · "
                                  f"Draft: {len(result.get('email_draft') or '')} chars")
                tracker.finish_run(run_id, failed=False)

            with self._lock:
                self._stats["received"]  += 1
                self._stats["processed"] += 1

            logger.info("[WORKFLOW] _process_submit done — run_id=%s", run_id)

        except Exception as exc:
            logger.error("[WORKFLOW] _process_submit error — run_id=%s: %s", run_id, exc, exc_info=True)
            if tracker and run_id:
                try:
                    tracker.node_done(run_id, "investigate", f"Error: {exc}", failed=True)
                    tracker.finish_run(run_id, failed=True)
                except Exception:
                    pass
            with self._lock:
                self._stats["errors"] += 1
            raise

    def submit_email(self, body: str, **kwargs) -> dict:
        """
        Nộp email trực tiếp (không qua file) — gọi synchronous.
        Dùng cho internal calls. HTTP endpoint dùng _process_submit + background thread.
        """
        from orchestrator import run_admin_investigation
        logger.info("[WORKFLOW] submit_email (sync) — %d chars", len(body))

        try:
            from workflow_tracker import get_tracker
            tracker = get_tracker()
            source = kwargs.get("subject", "http_submit") or "http_submit"
            run_id = tracker.start_run(source_file=source[:60])
        except Exception as exc:
            logger.debug("WorkflowTracker start skipped: %s", exc)
            tracker = None
            run_id  = None

        received_at = datetime.now().isoformat()
        try:
            _tracker_emit_intake(tracker, run_id, len(body))
            _tracker_emit_classify(tracker, run_id)

            if tracker and run_id:
                tracker.node_start(run_id, "investigate", "Khởi động AI investigation…")
                tracker.node_progress(run_id, "investigate", "Load Context", "running",
                                      "Loading business context from knowledge base")
                tracker.node_progress(run_id, "investigate", "Search VectorDB", "running",
                                      "Searching VectorDB for relevant documents")

            result = run_admin_investigation(body, **kwargs)

            if tracker and run_id:
                _tracker_finish_investigation(tracker, run_id, result)
                _tracker_emit_retrieve(tracker, run_id, result)
                _tracker_emit_review(tracker, run_id, result)

            fake_path = Path(f"http_submit_{datetime.now().strftime('%H%M%S')}.txt")
            _write_result(fake_path, result, received_at)

            if tracker and run_id:
                tracker.node_start(run_id, "report", "Generating final report and email draft")
                tracker.node_done(run_id, "report",
                                  f"Report: {len(result.get('final_report') or '')} chars · "
                                  f"Draft: {len(result.get('email_draft') or '')} chars")
                tracker.finish_run(run_id, failed=False)

            with self._lock:
                self._stats["received"]  += 1
                self._stats["processed"] += 1

            result = dict(result)
            result["__run_id"] = run_id
            return result

        except Exception as exc:
            if tracker and run_id:
                tracker.node_done(run_id, "investigate", f"Error: {exc}", failed=True)
                tracker.finish_run(run_id, failed=True)
            raise

    # ── Internal: file processing ─────────────────────────────────────────────

    def _process_file(self, path: Path) -> None:
        """Xử lý một file mới trong mail_in."""
        if path.suffix.lower() not in ACCEPTED_EXTENSIONS:
            return

        received_at = datetime.now().isoformat()
        logger.info("New mail_in file detected: %s", path.name)

        with self._lock:
            self._stats["received"] += 1

        # ── Workflow tracking ─────────────────────────────────────────────────
        try:
            from workflow_tracker import get_tracker
            tracker = get_tracker()
            run_id  = tracker.start_run(source_file=path.name)
        except Exception as exc:
            logger.debug("WorkflowTracker start skipped: %s", exc)
            tracker = None
            run_id  = None

        try:
            # INTAKE ──────────────────────────────────────────────────────────
            if tracker and run_id:
                tracker.node_start(run_id, "intake", f"Reading file: {path.name}")

            raw_email, payload = _parse_email_file(path)

            if not raw_email.strip():
                logger.warning("Empty email body in %s — skipping", path.name)
                if tracker and run_id:
                    tracker.node_done(run_id, "intake", "Empty email body — skipped", failed=True)
                    tracker.finish_run(run_id, failed=True)
                return

            if tracker and run_id:
                tracker.node_done(run_id, "intake",
                                  f"Parsed {len(raw_email)} chars · subject: {payload.get('subject','')[:50]}")

            # CLASSIFY ────────────────────────────────────────────────────────
            _tracker_emit_classify(tracker, run_id)

            # INVESTIGATE ─────────────────────────────────────────────────────
            if tracker and run_id:
                tracker.node_start(run_id, "investigate", "Starting AI investigation…")
                tracker.node_progress(run_id, "investigate", "Load Context", "running",
                                      "Loading business context from knowledge base")
                tracker.node_progress(run_id, "investigate", "Search VectorDB", "running",
                                      "Searching VectorDB for relevant documents")

            from orchestrator import run_admin_investigation
            result = run_admin_investigation(raw_email, **payload)

            if tracker and run_id:
                _tracker_finish_investigation(tracker, run_id, result)
                _tracker_emit_retrieve(tracker, run_id, result)
                _tracker_emit_review(tracker, run_id, result)

            out_path = _write_result(path, result, received_at)

            # REPORT ──────────────────────────────────────────────────────────
            if tracker and run_id:
                tracker.node_start(run_id, "report", "Generating final report and email draft")
                tracker.node_done(run_id, "report",
                                  f"Written → {out_path.name} · "
                                  f"report: {len(result.get('final_report') or '')} chars")
                tracker.finish_run(run_id, failed=False)

            with self._lock:
                self._stats["processed"] += 1

            logger.info(
                "Email processed: %s → report=%d chars | email=%d chars | out=%s",
                path.name,
                len(result.get("final_report") or ""),
                len(result.get("email_draft") or ""),
                out_path.name,
            )

        except Exception as exc:
            with self._lock:
                self._stats["errors"] += 1
            if tracker and run_id:
                tracker.node_done(run_id, "investigate", f"Error: {exc}", failed=True)
                tracker.finish_run(run_id, failed=True)
            logger.error("Error processing %s: %s", path.name, exc, exc_info=True)

    # ── Internal: watchdog setup ──────────────────────────────────────────────

    def _start_watcher(self) -> None:
        """Khởi động Watchdog observer trên thread riêng."""
        try:
            from watchdog.observers import Observer
            from watchdog.events    import FileSystemEventHandler, FileCreatedEvent

            mgr = self

            class _MailInHandler(FileSystemEventHandler):
                def on_created(self, event: FileCreatedEvent) -> None:
                    if event.is_directory:
                        return
                    path = Path(event.src_path)
                    if path.suffix.lower() not in ACCEPTED_EXTENSIONS:
                        return
                    # Dùng threading.Timer thay vì time.sleep() để không block Observer thread.
                    # time.sleep() trong callback của Watchdog sẽ freeze toàn bộ Observer
                    # khiến các sự kiện file system tiếp theo bị bỏ qua trong thời gian sleep.
                    t = threading.Timer(0.5, mgr._process_file, args=(path,))
                    t.daemon = True
                    t.start()

            observer = Observer()
            observer.schedule(_MailInHandler(), str(MAIL_IN), recursive=False)
            observer.start()
            self._observer = observer
            logger.info("Watchdog observer started on %s", MAIL_IN)

        except ImportError:
            logger.warning(
                "watchdog not installed — file watcher disabled. "
                "Install with: pip install watchdog"
            )
        except Exception as exc:
            logger.error("Watcher start failed: %s", exc)


# ── Module-level singleton ───────────────────────────────────────────────────
_workspace_manager: Optional[WorkspaceManager] = None


def get_workspace_manager() -> WorkspaceManager:
    global _workspace_manager
    if _workspace_manager is None:
        _workspace_manager = WorkspaceManager()
    return _workspace_manager


# =============================================================================
# FASTAPI ROUTER — /workspace/*
# =============================================================================

workspace_router = APIRouter(prefix="/workspace", tags=["workspace"])


@workspace_router.get("/status")
def workspace_status():
    """Trạng thái WorkspaceManager: watcher, số file chờ, thống kê."""
    return get_workspace_manager().get_status()


@workspace_router.get("/results")
def workspace_results(limit: int = 20):
    """Danh sách kết quả trong mail_out/ (mới nhất trước)."""
    if not MAIL_OUT.exists():
        return {"results": [], "total": 0}

    files = sorted(MAIL_OUT.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    items = []
    for f in files[:limit]:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            items.append({
                "filename":          f.name,
                "email_id":          data.get("email_id"),
                "investigation_id":  data.get("investigation_id"),
                "incident_id":       data.get("incident_id"),
                "source_file":       data.get("source_file"),
                "processed_at":      data.get("processed_at"),
                "review_status":     data.get("review_status")
                                     or (data.get("review") or {}).get("status"),
                "email_category":    (data.get("classification") or {}).get("email_category"),
                "subject":           (data.get("email") or {}).get("subject"),
                "sender":            (data.get("email") or {}).get("sender"),
                "report_length":     len(data.get("technical_report") or ""),
            })
        except Exception:
            items.append({"filename": f.name, "error": "parse failed"})

    return {"results": items, "total": len(files)}


@workspace_router.get("/results/{filename}")
def workspace_result_detail(filename: str):
    """Xem nội dung chi tiết một kết quả."""
    path = MAIL_OUT / filename
    if not path.exists() or path.suffix != ".json":
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Result file not found")
    return json.loads(path.read_text(encoding="utf-8"))


@workspace_router.post("/submit")
def workspace_submit(payload: dict):
    """
    Nộp email giả lập qua HTTP POST — NON-BLOCKING.

    Tạo workflow run_id ngay lập tức, xử lý AI trong background thread.
    Dashboard nhận run_id TRƯỚC khi LLM bắt đầu để hiển thị realtime graph.

    Body:     {"body": "email text", "subject": "...", "from": "..."}
    Response: {"ok": true, "run_id": "run-xxx", "message": "processing"}
    """
    body = payload.get("body") or payload.get("content") or ""
    if not body.strip():
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="'body' field is required and cannot be empty")

    extra = {k: v for k, v in payload.items() if k != "body"}

    # ── Tạo workflow run NGAY LẬP TỨC trước khi spawn thread ────────────────
    run_id = None
    try:
        from workflow_tracker import get_tracker
        source = extra.get("subject", "http_submit") or "http_submit"
        run_id = get_tracker().start_run(source_file=source[:60])
        logger.info("[WORKFLOW] Created run %s for HTTP submit — source=%s", run_id, source[:40])
    except Exception as exc:
        logger.warning("[WORKFLOW] Could not create tracker run: %s", exc)

    # ── Spawn background thread — KHÔNG block HTTP response ─────────────────
    mgr = get_workspace_manager()

    def _bg() -> None:
        logger.info("[WORKFLOW] Background submit started — run_id=%s", run_id)
        try:
            mgr._process_submit(body, run_id=run_id, **extra)
        except Exception as exc:
            logger.error("[WORKFLOW] Background submit failed — run_id=%s: %s", run_id, exc)

    t = threading.Thread(target=_bg, name=f"wf-submit-{run_id or 'none'}", daemon=True)
    t.start()

    # ── Return run_id NGAY (trước khi LLM bắt đầu) ──────────────────────────
    logger.info("[WORKFLOW] workspace_submit returning immediately — run_id=%s", run_id)
    return {
        "ok":      True,
        "run_id":  run_id,
        "message": "Email accepted — processing in background",
    }
