"""
kb_builder.py — Standalone Knowledge Base Builder

Chạy độc lập với AI Server (app.py). Hai chương trình không phụ thuộc nhau.

Usage:
    python kb_builder.py             # Build KB (auto-resume từ checkpoint)
    python kb_builder.py rebuild     # Force full rebuild (xóa checkpoint + flag)
    python kb_builder.py status      # Hiển thị trạng thái
    python kb_builder.py stop        # Gửi tín hiệu stop an toàn
    python kb_builder.py help        # Hướng dẫn

Safety guarantees:
    - Chỉ 1 process được chạy (PID lock + stale detection)
    - Resume tự động sau crash/mất điện (stage-based checkpoint)
    - Build vào tmp directory trước, atomic swap khi hoàn thành
    - Stop an toàn giữa các stage (không cắt ngang giữa chừng)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

_SCRIPT_DIR = Path(__file__).parent
load_dotenv(_SCRIPT_DIR / ".env")

# Windows UTF-8 fix
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, str(_SCRIPT_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("kb_builder")


# =============================================================================
# CONFIGURATION
# =============================================================================

DOCUMENT_ROOT    = Path(os.getenv("DOCUMENT_ROOT",    str(_SCRIPT_DIR / "knowledge"))).resolve()
SOURCE_CODE_ROOT = Path(os.getenv(
    "SOURCE_CODE_ROOT",
    os.getenv("WORK_DIR", str(_SCRIPT_DIR / "work"))
)).resolve()
CHROMA_DB_PATH   = Path(os.getenv("CHROMA_DB_PATH",   str(_SCRIPT_DIR / "chroma_db"))).resolve()
CHROMA_BUILD_DIR = CHROMA_DB_PATH.parent / "chroma_db_build"   # tmp build area

OLLAMA_BASE_URL  = (
    os.getenv("OLLAMA_API_BASE")
    or os.getenv("OLLAMA_BASE_URL")
    or "http://localhost:11434"
)
EMBEDDING_MODEL  = os.getenv("LLM_EMBEDDING_MODEL", "bge-m3")

GEN_WORKFLOWS     = os.getenv("AUTO_GENERATE_WORKFLOWS",     "true").lower() == "true"
GEN_ARCHITECTURE  = os.getenv("AUTO_GENERATE_ARCHITECTURE",  "true").lower() == "true"
GEN_API_CATALOG   = os.getenv("AUTO_GENERATE_API_CATALOG",   "true").lower() == "true"
GEN_DATABASE_DOCS = os.getenv("AUTO_GENERATE_DATABASE_DOCS", "true").lower() == "true"

CACHE_DIR           = DOCUMENT_ROOT / "cache"
LOCK_FILE           = CACHE_DIR / "kb_builder.lock"
CHECKPOINT_FILE     = CACHE_DIR / "checkpoint.json"
PROGRESS_FILE       = CACHE_DIR / "progress.json"
BUILD_HISTORY_FILE  = CACHE_DIR / "build_history.json"
STOP_FLAG_FILE      = CACHE_DIR / "stop.flag"
KB_INITIALIZED_FLAG = CACHE_DIR / "kb_initialized.flag"
FINGERPRINT_DB      = CACHE_DIR / "fingerprints.db"

LOCK_HEARTBEAT_S    = 30    # seconds between heartbeat writes
LOCK_STALE_S        = 120   # seconds since last heartbeat → stale lock
PROGRESS_WRITE_S    = 5     # seconds between progress.json writes
EMBED_BATCH_SIZE    = 50    # chunks per embedding batch

STAGES = ["scan", "generate_docs", "chunking", "embedding", "commit"]

# knowledge/ subdir → collection mapping (mirrors kb_generator.py)
_SUBDIR_COLLECTION: dict[str, str] = {
    "business":     "business_collection",
    "workflows":    "business_collection",
    "technical":    "technical_collection",
    "api":          "technical_collection",
    "database":     "technical_collection",
    "architecture": "technical_collection",
    "generated":    "technical_collection",
}


# =============================================================================
# HELPERS
# =============================================================================

def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")

def _now_ts() -> float:
    return time.time()

def _pid_alive(pid: int) -> bool:
    """Return True if a process with given PID is currently running."""
    try:
        if platform.system() == "Windows":
            import ctypes
            SYNCHRONIZE = 0x100000
            handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return True
            return False
        else:
            os.kill(pid, 0)
            return True
    except (ProcessLookupError, PermissionError, OSError):
        return False
    except Exception:
        return False


# =============================================================================
# LOCK MANAGER
# =============================================================================

class LockError(Exception):
    pass


class LockManager:
    """
    Process-level JSON lock file with PID + heartbeat.
    Stale detection: PID dead AND heartbeat older than LOCK_STALE_S.
    """

    def __init__(self) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._stop_hb = threading.Event()
        self._build_id = ""

    def acquire(self, build_id: str) -> None:
        self._build_id = build_id
        if LOCK_FILE.exists():
            try:
                data = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
            except Exception:
                data = {}
            if self._is_stale(data):
                logger.warning(
                    "[LOCK] Stale lock (PID=%s dead, heartbeat=%s). Auto-cleaning.",
                    data.get("pid"), data.get("heartbeat"),
                )
                LOCK_FILE.unlink(missing_ok=True)
            else:
                raise LockError(
                    f"KB Builder already running — PID={data.get('pid')}, "
                    f"host={data.get('host')}, started={data.get('started_at')}. "
                    f"Use 'python kb_builder.py stop' to stop it."
                )
        self._write_lock()
        self._start_heartbeat()
        logger.info("[LOCK] Acquired — PID=%d build_id=%s", os.getpid(), build_id)

    def release(self) -> None:
        self._stop_hb.set()
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=5)
        LOCK_FILE.unlink(missing_ok=True)
        logger.info("[LOCK] Released")

    def _write_lock(self) -> None:
        LOCK_FILE.write_text(json.dumps({
            "pid":        os.getpid(),
            "host":       socket.gethostname(),
            "build_id":   self._build_id,
            "started_at": _now_iso(),
            "heartbeat":  _now_iso(),
        }, indent=2), encoding="utf-8")

    def _update_heartbeat(self) -> None:
        try:
            if LOCK_FILE.exists():
                data = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
                data["heartbeat"] = _now_iso()
                LOCK_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _start_heartbeat(self) -> None:
        self._stop_hb.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, daemon=True, name="kb-heartbeat"
        )
        self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._stop_hb.wait(LOCK_HEARTBEAT_S):
            self._update_heartbeat()

    @staticmethod
    def _is_stale(data: dict) -> bool:
        pid = data.get("pid")
        if pid is None:
            return True
        try:
            if _pid_alive(int(pid)):
                return False   # process alive → not stale
        except Exception:
            pass
        # PID dead — check heartbeat age
        hb = data.get("heartbeat") or data.get("started_at")
        if not hb:
            return True
        try:
            ts = datetime.fromisoformat(hb).timestamp()
            return (_now_ts() - ts) > LOCK_STALE_S
        except Exception:
            return True

    @staticmethod
    def read_lock() -> Optional[dict]:
        try:
            if LOCK_FILE.exists():
                return json.loads(LOCK_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
        return None


# =============================================================================
# PROGRESS TRACKER
# =============================================================================

class ProgressTracker:
    """Writes knowledge/cache/progress.json for external monitoring."""

    def __init__(self) -> None:
        self._started_at   = _now_ts()
        self._last_write   = 0.0
        self._current: dict = {}

    def update(
        self,
        status: str,
        stage: str,
        processed: int,
        total: int,
        extra: Optional[dict] = None,
        force: bool = False,
    ) -> None:
        now     = _now_ts()
        pct     = round(processed / total * 100, 1) if total > 0 else 0.0
        elapsed = now - self._started_at
        eta: Optional[int] = None
        if processed > 0 and total > processed:
            eta = round(elapsed / processed * (total - processed))

        self._current = {
            "status":    status,
            "stage":     stage,
            "progress":  pct,
            "processed": processed,
            "total":     total,
            "started_at": datetime.fromtimestamp(self._started_at).isoformat(timespec="seconds"),
            "elapsed_s":  round(elapsed, 1),
            "eta_seconds": eta,
            **(extra or {}),
        }
        if force or (now - self._last_write) >= PROGRESS_WRITE_S:
            self._flush()
            self._last_write = now

    def done(self, status: str = "idle") -> None:
        self._current.update({"status": status, "progress": 100.0, "eta_seconds": None})
        self._flush()

    def _flush(self) -> None:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            PROGRESS_FILE.write_text(
                json.dumps(self._current, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception:
            pass

    @staticmethod
    def read() -> Optional[dict]:
        try:
            if PROGRESS_FILE.exists():
                return json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
        return None


# =============================================================================
# CHECKPOINT MANAGER
# =============================================================================

class CheckpointManager:
    """
    Stage-level checkpoint. Saves after each fully completed stage.
    On resume, skips already-finished stages.
    """

    def __init__(self) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict:
        try:
            if CHECKPOINT_FILE.exists():
                return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    def save(self, data: dict) -> None:
        try:
            CHECKPOINT_FILE.write_text(
                json.dumps({**data, "last_update": _now_iso()}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("[CKPT] save failed: %s", exc)

    def mark_complete(self, ckpt: dict, stage: str) -> dict:
        done = ckpt.setdefault("completed_stages", [])
        if stage not in done:
            done.append(stage)
        self.save(ckpt)
        logger.info("[CKPT] Stage '%s' complete", stage)
        return ckpt

    def is_done(self, ckpt: dict, stage: str) -> bool:
        return stage in ckpt.get("completed_stages", [])

    def clear(self) -> None:
        CHECKPOINT_FILE.unlink(missing_ok=True)
        logger.info("[CKPT] Cleared")


# =============================================================================
# BUILD HISTORY
# =============================================================================

class BuildHistoryLog:
    """Appends to knowledge/cache/build_history.json — keeps last 50 builds."""

    def append(self, entry: dict) -> None:
        history = self._read_all()
        history.append(entry)
        if len(history) > 50:
            history = history[-50:]
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            BUILD_HISTORY_FILE.write_text(
                json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:
            logger.warning("[HISTORY] write failed: %s", exc)

    def read(self, limit: int = 10) -> list:
        h = self._read_all()
        return h[-limit:] if limit > 0 else h

    def _read_all(self) -> list:
        try:
            if BUILD_HISTORY_FILE.exists():
                return json.loads(BUILD_HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
        return []


# =============================================================================
# STOP FLAG
# =============================================================================

def stop_requested() -> bool:
    return STOP_FLAG_FILE.exists()

def clear_stop_flag() -> None:
    STOP_FLAG_FILE.unlink(missing_ok=True)

def create_stop_flag() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    STOP_FLAG_FILE.write_text(_now_iso(), encoding="utf-8")


# =============================================================================
# BUILD ID
# =============================================================================

def _next_build_id() -> str:
    today = datetime.now().strftime("%Y%m%d")
    history = BuildHistoryLog().read(limit=0)
    todays = [
        h["build_id"] for h in history
        if h.get("build_id", "").startswith(f"KB-{today}-")
    ]
    if todays:
        nums = [int(b.split("-")[-1]) for b in todays if b.split("-")[-1].isdigit()]
        return f"KB-{today}-{(max(nums) + 1):03d}" if nums else f"KB-{today}-002"
    return f"KB-{today}-001"


# =============================================================================
# KB BUILDER — MAIN ORCHESTRATOR
# =============================================================================

class KBBuilder:
    """
    Standalone KB Builder.

    Pipeline:
        Stage 1 — scan:           SourceCodeScanner.scan()  → file list
        Stage 2 — generate_docs:  LLMDocumentGenerator per file → .md on disk
        Stage 3 — chunking:       SemanticMarkdownChunker  → GeneratedChunk list
        Stage 4 — embedding:      embed into chroma_db_build/ (tmp)
        Stage 5 — commit:         atomic swap chroma_db_build/ → chroma_db/
    """

    def __init__(self) -> None:
        self._lock     = LockManager()
        self._progress = ProgressTracker()
        self._ckpt     = CheckpointManager()
        self._history  = BuildHistoryLog()
        self._build_id = ""

    # ── Public entry ──────────────────────────────────────────────────────────

    def run(self, rebuild: bool = False) -> bool:
        """Run the full pipeline. Returns True on success."""
        self._build_id = _next_build_id()
        try:
            self._lock.acquire(self._build_id)
        except LockError as exc:
            print(f"\nERROR: {exc}\n")
            return False

        clear_stop_flag()
        t0 = _now_ts()
        result: dict = {
            "build_id":       self._build_id,
            "started_at":     _now_iso(),
            "completed_at":   None,
            "status":         "running",
            "stages_done":    [],
            "files_scanned":  0,
            "docs_generated": 0,
            "chunks_embedded":0,
            "errors":         [],
            "elapsed_s":      0.0,
        }

        try:
            ckpt = self._ckpt.load()
            if rebuild:
                logger.info("[BUILD] rebuild=True — clearing checkpoint, flag, and tmp dir")
                self._ckpt.clear()
                ckpt = {}
                KB_INITIALIZED_FLAG.unlink(missing_ok=True)
                _rmtree_safe(CHROMA_BUILD_DIR)
            else:
                prev_id = ckpt.get("build_id")
                if prev_id and prev_id != self._build_id:
                    logger.info("[BUILD] Resuming previous build: %s", prev_id)
                    self._build_id = prev_id
                    result["build_id"] = prev_id

            if "build_id" not in ckpt:
                ckpt["build_id"] = self._build_id

            # ── Stage 1: Source Scan ──────────────────────────────────────────
            if self._ckpt.is_done(ckpt, "scan"):
                logger.info("[STAGE 1/5] scan — skipping (already done)")
                all_files = [(Path(p), ft) for p, ft in ckpt.get("scan_files", [])]
            else:
                if stop_requested():
                    return self._abort(result, t0, "stop before scan")
                all_files = self._stage_scan()
                ckpt["scan_files"]  = [(str(p), ft) for p, ft in all_files]
                ckpt["total_files"] = len(all_files)
                ckpt = self._ckpt.mark_complete(ckpt, "scan")
                result["stages_done"].append("scan")

            result["files_scanned"] = len(all_files)
            if not all_files:
                return self._abort(result, t0, f"no source files in {SOURCE_CODE_ROOT}")

            # ── Stage 2: Document Generation ─────────────────────────────────
            if self._ckpt.is_done(ckpt, "generate_docs"):
                logger.info("[STAGE 2/5] generate_docs — skipping (already done)")
                result["docs_generated"] = ckpt.get("docs_generated", 0)
            else:
                if stop_requested():
                    return self._abort(result, t0, "stop before generate_docs")
                n_docs = self._stage_generate_docs(all_files, result)
                result["docs_generated"] = n_docs
                ckpt["docs_generated"]   = n_docs
                ckpt = self._ckpt.mark_complete(ckpt, "generate_docs")
                result["stages_done"].append("generate_docs")

            # ── Stage 3: Chunking ─────────────────────────────────────────────
            if self._ckpt.is_done(ckpt, "chunking"):
                logger.info("[STAGE 3/5] chunking — re-loading from disk (stage done)")
            if stop_requested():
                return self._abort(result, t0, "stop before chunking")
            # Always re-chunk from disk (fast, no LLM, no need to cache in checkpoint)
            chunks = self._stage_chunking()
            if not self._ckpt.is_done(ckpt, "chunking"):
                ckpt["chunks_total"] = len(chunks)
                ckpt = self._ckpt.mark_complete(ckpt, "chunking")
                result["stages_done"].append("chunking")

            # ── Stage 4: Embedding into tmp ───────────────────────────────────
            if self._ckpt.is_done(ckpt, "embedding"):
                logger.info("[STAGE 4/5] embedding — skipping (already done)")
                result["chunks_embedded"] = ckpt.get("chunks_embedded", 0)
            else:
                if stop_requested():
                    return self._abort(result, t0, "stop before embedding")
                # If tmp dir exists from a crashed run, clean it first
                if CHROMA_BUILD_DIR.exists():
                    logger.info("[STAGE 4/5] Removing stale tmp dir from previous run")
                    _rmtree_safe(CHROMA_BUILD_DIR)
                n_emb = self._stage_embedding(chunks, result)
                result["chunks_embedded"] = n_emb
                ckpt["chunks_embedded"]   = n_emb
                ckpt = self._ckpt.mark_complete(ckpt, "embedding")
                result["stages_done"].append("embedding")

            # ── Stage 5: Atomic Commit ────────────────────────────────────────
            if stop_requested():
                return self._abort(result, t0, "stop before commit")
            self._stage_commit(result)
            ckpt = self._ckpt.mark_complete(ckpt, "commit")
            result["stages_done"].append("commit")

            result["status"] = "success"
            self._write_flag(result)
            self._ckpt.clear()
            return True

        except InterruptedError as exc:
            logger.info("[BUILD] Stopped: %s", exc)
            result["status"]  = "stopped"
            result["errors"].append(str(exc))
            return False

        except Exception as exc:
            logger.error("[BUILD] Fatal: %s", exc, exc_info=True)
            result["errors"].append(f"fatal: {exc}")
            result["status"] = "failed"
            return False

        finally:
            result["completed_at"] = _now_iso()
            result["elapsed_s"]    = round(_now_ts() - t0, 2)
            self._history.append(result)
            self._progress.done(result["status"])
            self._lock.release()
            _print_summary(result)

    # ── Stage 1: Scan ────────────────────────────────────────────────────────

    def _stage_scan(self) -> list[tuple[Path, str]]:
        logger.info("[STAGE 1/5] Source Scan — root: %s", SOURCE_CODE_ROOT)
        self._progress.update("running", "scan", 0, 1, force=True)
        from kb_generator import SourceCodeScanner
        groups    = SourceCodeScanner.scan(SOURCE_CODE_ROOT)
        all_files = [(p, ft) for ft, paths in groups.items() for p in paths]
        self._progress.update("running", "scan", 1, 1, {"total_files": len(all_files)}, force=True)
        logger.info("[STAGE 1/5] Found %d source files", len(all_files))
        return all_files

    # ── Stage 2: Document Generation ─────────────────────────────────────────

    def _stage_generate_docs(
        self, all_files: list[tuple[Path, str]], result: dict
    ) -> int:
        from kb_generator import (
            FingerprintStore, SourceCodeScanner, LLMDocumentGenerator,
            LangGraphDocumenter, SemanticMarkdownChunker,
        )

        logger.info("[STAGE 2/5] Generate Docs — checking %d files", len(all_files))
        self._ensure_knowledge_dirs()

        fp_store = FingerprintStore(FINGERPRINT_DB)
        existing = fp_store.get_all()

        # Only process files whose hash changed
        changed: list[tuple[Path, str]] = []
        for path, ftype in all_files:
            try:
                h = SourceCodeScanner.file_hash(path)
                if existing.get(str(path)) != h:
                    changed.append((path, ftype))
            except Exception:
                changed.append((path, ftype))

        logger.info("[STAGE 2/5] %d/%d files need (re)generation", len(changed), len(all_files))
        total      = len(changed) + 1   # +1 for architecture doc
        n_docs     = 0
        summaries: dict[str, str] = {}

        for idx, (path, ftype) in enumerate(changed):
            if stop_requested():
                logger.info("[STAGE 2/5] Stop requested — %d docs done so far", n_docs)
                # Don't mark stage complete; fingerprints act as per-file checkpoint
                self._progress.update("stopping", "generate_docs", idx, total, force=True)
                raise InterruptedError("stop requested during generate_docs")

            self._progress.update("running", "generate_docs", idx, total, {
                "current_file": path.name,
                "docs_generated": n_docs,
            })

            try:
                res = self._process_file(path, ftype)
                if res is None:
                    continue
                doc_path, _chunks, intro = res
                n_docs += 1
                if intro:
                    summaries[path.stem] = intro[:600]
                fp_store.save(str(path), SourceCodeScanner.file_hash(path), str(doc_path), ftype)
            except Exception as exc:
                msg = f"{path.name}: {exc}"
                result["errors"].append(msg)
                logger.error("[STAGE 2/5] Error on %s: %s", path.name, exc)

        # Architecture summary doc
        if GEN_ARCHITECTURE and summaries:
            self._progress.update("running", "generate_docs", total - 1, total, {
                "current_file": "system_architecture",
                "docs_generated": n_docs,
            }, force=True)
            logger.info("[STAGE 2/5] Generating architecture doc (%d modules)", len(summaries))
            gen  = LLMDocumentGenerator(lang="Vietnamese")
            arch = gen.generate_architecture_doc(summaries)
            if arch and len(arch.strip()) >= 100:
                arch_path = DOCUMENT_ROOT / "architecture" / "system_architecture.md"
                arch_path.parent.mkdir(parents=True, exist_ok=True)
                arch_path.write_text(arch, encoding="utf-8")
                n_docs += 1

        self._progress.update("running", "generate_docs", total, total,
                              {"docs_generated": n_docs}, force=True)
        logger.info("[STAGE 2/5] Done — %d docs generated", n_docs)
        return n_docs

    # ── Stage 3: Chunking ─────────────────────────────────────────────────────

    def _stage_chunking(self) -> list:
        """
        Read all generated .md files from knowledge/ subdirs and chunk them.
        This is fast (no LLM), so we always re-run it even on resume.
        """
        from kb_generator import SemanticMarkdownChunker
        logger.info("[STAGE 3/5] Chunking — reading from %s", DOCUMENT_ROOT)
        self._progress.update("running", "chunking", 0, 1, force=True)

        md_files: list[tuple[Path, str]] = []
        for subdir, collection in _SUBDIR_COLLECTION.items():
            d = DOCUMENT_ROOT / subdir
            if d.is_dir():
                for f in sorted(d.glob("*.md")):
                    md_files.append((f, collection))

        logger.info("[STAGE 3/5] %d .md files to chunk", len(md_files))
        chunks: list = []
        for idx, (f, collection) in enumerate(md_files):
            self._progress.update("running", "chunking", idx, len(md_files), {
                "current_file": f.name
            })
            try:
                content = f.read_text(encoding="utf-8", errors="replace")
                if not content.strip():
                    continue
                subdir_name = f.parent.name
                base_meta = {
                    "source_type":   "generated_document",
                    "document_type": subdir_name.rstrip("s"),
                    "module":        f.stem.replace("_doc", ""),
                    "source_file":   str(f),
                    "doc_file":      str(f),
                    "collection":    collection,
                }
                chunks.extend(SemanticMarkdownChunker.chunk(content, base_meta))
            except Exception as exc:
                logger.error("[STAGE 3/5] Chunk error %s: %s", f.name, exc)

        self._progress.update("running", "chunking", len(md_files), len(md_files),
                              {"chunks_total": len(chunks)}, force=True)
        logger.info("[STAGE 3/5] Done — %d chunks", len(chunks))
        return chunks

    # ── Stage 4: Embedding into tmp dir ───────────────────────────────────────

    def _stage_embedding(self, chunks: list, result: dict) -> int:
        """Embed all chunks into CHROMA_BUILD_DIR (tmp). Never touches live collections."""
        logger.info("[STAGE 4/5] Embedding — %d chunks → %s", len(chunks), CHROMA_BUILD_DIR)
        CHROMA_BUILD_DIR.mkdir(parents=True, exist_ok=True)
        self._progress.update("running", "embedding", 0, len(chunks), force=True)

        from vector_store import LocalKnowledgeBase
        tmp_kb  = LocalKnowledgeBase(
            chroma_base_path=str(CHROMA_BUILD_DIR),
            embedding_model=EMBEDDING_MODEL,
            ollama_base_url=OLLAMA_BASE_URL,
        )

        total    = len(chunks)
        embedded = 0

        # Group by collection to batch efficiently
        by_col: dict[str, list] = {}
        for c in chunks:
            col = c.collection or "technical_collection"
            by_col.setdefault(col, []).append(c)

        for col_name, col_chunks in by_col.items():
            logger.info("[STAGE 4/5] Embedding %d chunks → %s", len(col_chunks), col_name)
            for batch_start in range(0, len(col_chunks), EMBED_BATCH_SIZE):
                if stop_requested():
                    logger.info("[STAGE 4/5] Stop requested — cleaning tmp dir")
                    _rmtree_safe(CHROMA_BUILD_DIR)
                    raise InterruptedError("stop requested during embedding")

                batch = col_chunks[batch_start : batch_start + EMBED_BATCH_SIZE]
                try:
                    n = tmp_kb.ingest_generated_documents(batch)
                    embedded += n
                except Exception as exc:
                    msg = f"embed batch ({col_name} @{batch_start}): {exc}"
                    result["errors"].append(msg)
                    logger.error("[STAGE 4/5] %s", msg)

                self._progress.update("running", "embedding", embedded, total, {
                    "current_collection": col_name,
                })

        self._progress.update("running", "embedding", total, total,
                              {"chunks_embedded": embedded}, force=True)
        logger.info("[STAGE 4/5] Done — %d chunks embedded to tmp", embedded)
        return embedded

    # ── Stage 5: Atomic Commit ────────────────────────────────────────────────

    def _stage_commit(self, result: dict) -> None:
        """
        Atomic swap: chroma_db_build/{col}/ → chroma_db/{col}/

        For technical_collection: full replace (all data is kb_generator).
        For business_collection:  replace kb_generator chunks, preserve data_pipeline chunks.

        On Windows, shutil.move within the same drive uses os.rename (instantaneous).
        """
        logger.info("[STAGE 5/5] Commit — swap tmp → live")
        self._progress.update("running", "commit", 0, 2, force=True)
        CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)

        for i, col_name in enumerate(["technical_collection", "business_collection"]):
            tmp_col  = CHROMA_BUILD_DIR / col_name
            live_col = CHROMA_DB_PATH   / col_name
            bak_col  = CHROMA_DB_PATH   / f"{col_name}_bak"

            if not tmp_col.exists():
                logger.warning("[COMMIT] tmp/%s missing — skipping", col_name)
                continue

            # Crash recovery: if bak exists but live doesn't, restore first
            if bak_col.exists() and not live_col.exists():
                logger.warning("[COMMIT] Orphan backup found — restoring %s", col_name)
                try:
                    shutil.move(str(bak_col), str(live_col))
                except Exception as exc:
                    logger.error("[COMMIT] Restore failed: %s", exc)

            try:
                # Step 1: backup live → _bak (fast rename, same drive)
                if live_col.exists():
                    if bak_col.exists():
                        shutil.rmtree(str(bak_col))
                    shutil.move(str(live_col), str(bak_col))
                    logger.info("[COMMIT] %s → %s_bak", col_name, col_name)

                # Step 2: promote tmp → live
                shutil.move(str(tmp_col), str(live_col))
                logger.info("[COMMIT] %s_tmp → %s (live)", col_name, col_name)

                # Step 3: merge back data_pipeline docs (business only)
                if col_name == "business_collection" and bak_col.exists():
                    self._merge_pipeline_docs(bak_col, live_col)

                # Step 4: delete backup
                _rmtree_safe(bak_col)
                logger.info("[COMMIT] Removed %s_bak", col_name)

            except Exception as exc:
                logger.error("[COMMIT] Swap failed for %s: %s", col_name, exc)
                result["errors"].append(f"commit swap {col_name}: {exc}")
                # Attempt rollback
                if bak_col.exists() and not live_col.exists():
                    try:
                        shutil.move(str(bak_col), str(live_col))
                        logger.info("[COMMIT] Rollback: restored %s from backup", col_name)
                    except Exception as rb_exc:
                        logger.error("[COMMIT] Rollback failed: %s", rb_exc)

            self._progress.update("running", "commit", i + 1, 2, force=True)

        # Clean up the tmp build root
        _rmtree_safe(CHROMA_BUILD_DIR)
        logger.info("[STAGE 5/5] Commit complete")

    def _merge_pipeline_docs(self, bak_col: Path, live_col: Path) -> None:
        """
        Copy non-kb_generator chunks from backup back into live business_collection.
        These are data_pipeline documents that must be preserved across KB rebuilds.
        """
        try:
            import chromadb as _cdb

            bak_client = _cdb.PersistentClient(path=str(bak_col))
            bak_colls  = bak_client.list_collections()
            if not bak_colls:
                return
            bak_coll = bak_client.get_collection(bak_colls[0].name)

            # Fetch all docs (include embeddings for fast re-insert without re-embedding)
            all_data  = bak_coll.get(include=["documents", "metadatas", "embeddings"])
            ids       = all_data.get("ids", []) or []
            docs      = all_data.get("documents", []) or []
            metas     = all_data.get("metadatas", []) or []
            embs      = all_data.get("embeddings") or []

            # Keep only pipeline docs (source_type != "generated_document")
            pipeline = [
                (i, d, m, e if embs else None)
                for i, d, m, e in zip(
                    ids, docs, metas,
                    embs if embs else [None] * len(ids)
                )
                if not (m or {}).get("source_type") == "generated_document"
            ]
            if not pipeline:
                logger.info("[COMMIT] No pipeline docs in backup — nothing to merge")
                return

            logger.info("[COMMIT] Merging %d pipeline docs back into business_collection", len(pipeline))

            live_client = _cdb.PersistentClient(path=str(live_col))
            live_colls  = live_client.list_collections()
            if not live_colls:
                return
            live_coll = live_client.get_collection(live_colls[0].name)

            BATCH = 500
            for start in range(0, len(pipeline), BATCH):
                batch  = pipeline[start : start + BATCH]
                b_ids  = [x[0] for x in batch]
                b_docs = [x[1] for x in batch]
                b_meta = [x[2] for x in batch]
                b_embs = [x[3] for x in batch]
                if b_embs and b_embs[0] is not None:
                    live_coll.add(ids=b_ids, documents=b_docs,
                                  metadatas=b_meta, embeddings=b_embs)
                else:
                    live_coll.add(ids=b_ids, documents=b_docs, metadatas=b_meta)

            logger.info("[COMMIT] Merged %d pipeline docs", len(pipeline))

        except Exception as exc:
            logger.warning("[COMMIT] Merge pipeline docs (non-fatal): %s", exc)

    # ── Process one source file → (doc_path, chunks, intro) ──────────────────

    def _process_file(
        self, path: Path, ftype: str
    ) -> Optional[tuple[Path, list, str]]:
        from kb_generator import (
            LLMDocumentGenerator, LangGraphDocumenter, SemanticMarkdownChunker,
        )

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            logger.warning("[PROCESS] Cannot read %s: %s", path, exc)
            return None

        if not content.strip():
            return None

        gen           = LLMDocumentGenerator(lang="Vietnamese")
        markdown      = None
        doc_subdir    = "technical"
        document_type = "module"
        collection    = "technical_collection"

        if ftype == "workflow" and GEN_WORKFLOWS:
            markdown = LangGraphDocumenter.generate(path, content)
            if markdown is None:
                markdown = gen.generate_flow_doc(path, content)
            doc_subdir    = "workflows"
            document_type = "workflow"
            collection    = "business_collection"

        elif ftype == "route" and GEN_API_CATALOG:
            api_doc    = gen.generate_api_doc(path, content)
            module_doc = gen.generate_module_doc(path, content)
            markdown   = (api_doc + "\n\n---\n\n" + module_doc) if api_doc else module_doc
            doc_subdir    = "api"
            document_type = "api"
            collection    = "technical_collection"

        elif ftype == "database" and GEN_DATABASE_DOCS:
            markdown      = gen.generate_db_doc(path, content)
            doc_subdir    = "database"
            document_type = "database"
            collection    = "technical_collection"

        elif ftype == "model" and GEN_DATABASE_DOCS:
            db_doc  = gen.generate_db_doc(path, content)
            mod_doc = gen.generate_module_doc(path, content)
            markdown      = (db_doc + "\n\n---\n\n" + mod_doc) if db_doc else mod_doc
            doc_subdir    = "database"
            document_type = "database"
            collection    = "technical_collection"

        else:
            mod_doc  = gen.generate_module_doc(path, content)
            flow_doc = gen.generate_flow_doc(path, content) if ftype == "service" else ""
            markdown  = (mod_doc + "\n\n---\n\n" + flow_doc) if flow_doc else mod_doc

        if not markdown or len(markdown.strip()) < 50:
            logger.warning("[PROCESS] Empty doc for %s", path.name)
            return None

        doc_path = DOCUMENT_ROOT / doc_subdir / f"{path.stem}_doc.md"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(markdown, encoding="utf-8")

        base_meta = {
            "source_type":   "generated_document",
            "document_type": document_type,
            "module":        path.stem,
            "source_file":   str(path),
            "doc_file":      str(doc_path),
            "collection":    collection,
        }
        chunks = SemanticMarkdownChunker.chunk(markdown, base_meta)
        intro  = next((c.content for c in chunks if "## Purpose" in c.content), "")

        logger.info("[PROCESS] %-40s [%s] → %s (%d chunks)",
                    path.name, ftype, doc_path.name, len(chunks))
        return doc_path, chunks, intro

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _ensure_knowledge_dirs(self) -> None:
        for d in ("business", "technical", "api", "database",
                  "workflows", "architecture", "generated", "cache"):
            (DOCUMENT_ROOT / d).mkdir(parents=True, exist_ok=True)

    def _write_flag(self, result: dict) -> None:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            KB_INITIALIZED_FLAG.write_text(json.dumps({
                "build_id":        result["build_id"],
                "created_at":      _now_iso(),
                "docs_generated":  result.get("docs_generated", 0),
                "chunks_embedded": result.get("chunks_embedded", 0),
                "files_scanned":   result.get("files_scanned", 0),
                "elapsed_s":       result.get("elapsed_s", 0),
                "errors":          len(result.get("errors", [])),
                "source_root":     str(SOURCE_CODE_ROOT),
                "document_root":   str(DOCUMENT_ROOT),
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("[BUILD] Initialization flag written: %s", KB_INITIALIZED_FLAG)
        except Exception as exc:
            logger.error("[BUILD] Flag write failed: %s", exc)

    def _abort(self, result: dict, t0: float, reason: str) -> bool:
        logger.info("[BUILD] Aborted: %s", reason)
        result["status"] = "aborted"
        result["errors"].append(reason)
        result["elapsed_s"] = round(_now_ts() - t0, 2)
        return False


# =============================================================================
# SHARED UTILITIES
# =============================================================================

def _rmtree_safe(path: Path) -> None:
    try:
        if path.exists():
            shutil.rmtree(str(path))
    except Exception as exc:
        logger.warning("rmtree failed for %s: %s", path, exc)


def _print_summary(result: dict) -> None:
    status   = result.get("status", "?")
    elapsed  = result.get("elapsed_s", 0)
    build_id = result.get("build_id", "?")
    docs     = result.get("docs_generated", 0)
    chunks   = result.get("chunks_embedded", 0)
    errors   = result.get("errors", [])
    sep      = "─" * 55
    print(f"\n  {sep}")
    print(f"  KB Build: {build_id}")
    print(f"  Status  : {status.upper()}")
    print(f"  Elapsed : {elapsed:.1f}s")
    print(f"  Docs    : {docs}")
    print(f"  Chunks  : {chunks}")
    if errors:
        print(f"  Errors  : {len(errors)}")
        for e in errors[:5]:
            print(f"    • {e}")
    print(f"  {sep}\n")


# =============================================================================
# CLI COMMANDS
# =============================================================================

def cmd_build(rebuild: bool = False) -> None:
    builder = KBBuilder()
    ok = builder.run(rebuild=rebuild)
    sys.exit(0 if ok else 1)


def cmd_status() -> None:
    lock     = LockManager.read_lock()
    progress = ProgressTracker.read()
    history  = BuildHistoryLog().read(limit=5)
    flag_ok  = KB_INITIALIZED_FLAG.exists()
    flag     = None
    if flag_ok:
        try:
            flag = json.loads(KB_INITIALIZED_FLAG.read_text(encoding="utf-8"))
        except Exception:
            pass
    ckpt = CheckpointManager().load()

    sep = "─" * 55
    print(f"\n  KB Builder — Status")
    print(f"  {sep}")

    # Running?
    if lock:
        pid   = lock.get("pid", "?")
        alive = _pid_alive(int(pid)) if str(pid).isdigit() else False
        state = "RUNNING" if alive else "STALE LOCK (process dead)"
        print(f"  Process    : {state}")
        print(f"  PID        : {pid} on {lock.get('host','?')}")
        print(f"  Build ID   : {lock.get('build_id','?')}")
        print(f"  Started    : {lock.get('started_at','?')}")
        print(f"  Heartbeat  : {lock.get('heartbeat','?')}")
    else:
        print(f"  Process    : Idle (not running)")

    # Stop flag
    if stop_requested():
        print(f"  Stop flag  : SET (worker will stop between stages)")

    # Progress
    if progress:
        pct    = progress.get("progress", 0)
        eta    = progress.get("eta_seconds")
        elapsed= progress.get("elapsed_s", 0)
        print(f"  {sep}")
        print(f"  Stage      : {progress.get('stage','?')}")
        print(f"  Progress   : {pct:.1f}%  ({progress.get('processed',0)}/{progress.get('total',0)})")
        print(f"  Elapsed    : {elapsed:.0f}s")
        if eta is not None:
            m, s = divmod(int(eta), 60)
            print(f"  ETA        : {m}m {s}s" if m else f"  ETA        : {s}s")

    # Checkpoint
    if ckpt.get("completed_stages"):
        print(f"  {sep}")
        print(f"  Checkpoint : {' → '.join(ckpt['completed_stages'])}")
        print(f"  Resumable  : YES (run without 'rebuild' to continue)")

    # Initialized flag
    print(f"  {sep}")
    print(f"  KB Ready   : {'YES' if flag_ok else 'NO'}")
    if flag:
        print(f"  Build ID   : {flag.get('build_id','?')}")
        print(f"  Built at   : {flag.get('created_at','?')}")
        print(f"  Files      : {flag.get('files_scanned','?')} scanned")
        print(f"  Docs       : {flag.get('docs_generated','?')}")
        print(f"  Chunks     : {flag.get('chunks_embedded','?')}")
        print(f"  Errors     : {flag.get('errors','?')}")

    # Recent builds
    if history:
        print(f"  {sep}")
        print(f"  Recent Builds:")
        for h in reversed(history):
            nerrs = len(h.get("errors", []))
            print(
                f"    {h.get('build_id','?'):20}  "
                f"{h.get('status','?'):10}  "
                f"{h.get('elapsed_s',0):6.0f}s  "
                f"{h.get('docs_generated',0):4} docs  "
                f"{nerrs} err  "
                f"{h.get('started_at','?')}"
            )

    print(f"  {sep}\n")


def cmd_stop() -> None:
    lock = LockManager.read_lock()
    if not lock:
        print("KB Builder is not running (no lock file).")
        return
    pid = lock.get("pid")
    if pid and not _pid_alive(int(pid)):
        print(f"Process PID={pid} is already dead. Lock is stale.")
        print("Run 'python kb_builder.py status' for details.")
        return
    create_stop_flag()
    print(f"\nStop signal sent.")
    print(f"KB Builder (PID={pid}) will finish the current stage and exit cleanly.")
    print(f"Progress is saved — run 'python kb_builder.py' to resume later.\n")


# =============================================================================
# MAIN
# =============================================================================

_HELP = """\
  KB Builder — Standalone Knowledge Base Builder
  ─────────────────────────────────────────────────────
  python kb_builder.py             Build KB (resume from checkpoint if any)
  python kb_builder.py rebuild     Force full rebuild (ignore checkpoint/flag)
  python kb_builder.py status      Show current status and recent builds
  python kb_builder.py stop        Signal safe stop (completes current stage)
  python kb_builder.py help        Show this help

  Stages: scan → generate_docs → chunking → embedding → commit
  Files:  knowledge/cache/kb_builder.lock  (process lock)
          knowledge/cache/checkpoint.json  (resume state)
          knowledge/cache/progress.json    (real-time progress)
          knowledge/cache/build_history.json
          knowledge/cache/kb_initialized.flag
          chroma_db_build/                 (tmp — removed after commit)
"""


def main() -> None:
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else "build"

    if cmd in ("build", "run", "start"):
        cmd_build(rebuild=False)
    elif cmd in ("rebuild", "force", "full"):
        print("Force full rebuild — ignoring checkpoint and initialization flag.")
        cmd_build(rebuild=True)
    elif cmd == "status":
        cmd_status()
    elif cmd == "stop":
        cmd_stop()
    elif cmd in ("help", "-h", "--help"):
        print(_HELP)
    else:
        print(f"Unknown command: '{cmd}'")
        print("Usage: python kb_builder.py [build|rebuild|status|stop|help]")
        sys.exit(1)


if __name__ == "__main__":
    main()
