"""
kb_config.py — Single source of truth for all Knowledge Base configuration.

RULES:
  - This is the ONLY module that calls load_dotenv() for KB configuration.
  - All other KB modules must import from here rather than calling os.getenv()
    for KB paths directly.
  - Every path function is a runtime call (never frozen at import time), so
    changing KB_CHROMA_PATH in .env and reloading is always reflected correctly.

Directory layout (relative to live KB root):
  <live>/                       ← active database (KB_CHROMA_PATH)
      business_collection/
      technical_collection/
      source_code_collection/
      parent_docs.db
  <live>_build/                 ← isolated build area (never touched by app)
  <live>_archive/               ← previous versions, kept for rollback
      YYYYMMDD_HHMMSS/
"""

import os
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).parent.resolve()

# Load .env exactly once — all other KB modules must NOT call load_dotenv()
# for KB-related configuration.
load_dotenv(_ROOT / ".env")


# ── Runtime-resolved path functions ──────────────────────────────────────────
# Each function calls os.getenv() fresh on every invocation so that a runtime
# change to os.environ (e.g., from the migrate endpoint or a reload) is always
# reflected without a process restart.


def get_kb_path() -> Path:
    """Active KB root — resolved fresh on every call, never frozen at import."""
    return Path(
        os.getenv("KB_CHROMA_PATH", str(_ROOT / "chroma_db"))
    ).resolve()


def get_kb_build_path() -> Path:
    """
    Temporary build directory — completely isolated from the live path.
    kb_builder writes here during Stages 1–4; Stage 5 publishes it to live.
    The app never reads from this directory.
    """
    base = get_kb_path()
    return base.parent / (base.name + "_build")


def get_kb_archive_path() -> Path:
    """
    Archive root for previous KB versions.
    KBRegistry.publish() archives the old live KB here before activating a new one,
    enabling rollback without data loss.
    """
    base = get_kb_path()
    return base.parent / (base.name + "_archive")


def get_meta_db_path() -> Path:
    """SQLite path for document metadata (upload tracking, parent-child chunks)."""
    return Path(
        os.getenv("KB_META_DB_PATH", str(_ROOT / "kb_meta.db"))
    ).resolve()


def get_uploads_dir() -> Path:
    """Directory where user-uploaded files are stored before indexing."""
    return Path(
        os.getenv("KB_UPLOADS_DIR", str(_ROOT / "knowledge" / "uploads"))
    ).resolve()


def get_document_root() -> Path:
    """Root directory for business documents and generated KB docs."""
    return Path(
        os.getenv("DOCUMENT_ROOT", str(_ROOT / "knowledge"))
    ).resolve()


def get_source_code_root() -> Path:
    """Root directory of the source code to be indexed for the technical KB."""
    return Path(
        os.getenv(
            "SOURCE_CODE_ROOT",
            os.getenv("WORK_DIR", str(_ROOT / "work")),
        )
    ).resolve()


def get_ai_service_url() -> str:
    """Base URL of the running AI Service (used by kb_builder to call commit-build)."""
    return os.getenv("AI_SERVICE_URL", "http://localhost:8000").rstrip("/")
