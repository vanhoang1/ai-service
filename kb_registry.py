"""
kb_registry.py — KBRegistry: single owner of all Chroma clients.

Replaces the old module-level Double-Checked-Locking singleton with a proper
KBRegistry class that:

  - Owns one LocalKnowledgeBase instance at a time
  - Closes ChromaDB clients correctly before any filesystem rename — eliminating
    the Windows SQLite file-lock failure in kb_builder Stage 5 (atomic commit)
  - Publishes a completed KB build atomically: build → archive → live
  - Validates every new KB before activating it, with automatic rollback on failure
  - Detects stale build directories and orphan Chroma databases on startup
  - Preserves data_pipeline documents across KB rebuilds (pipeline doc merge)

Public API (backward-compatible):
    get_kb_instance()   → LocalKnowledgeBase   (drop-in replacement for old singleton)
    reset_kb_instance() → None                 (for unit tests only)

New API:
    get_registry()               → KBRegistry
    registry.publish(build_path) → dict        (atomic KB swap)
    registry.reload(new_path)    → LocalKnowledgeBase
    registry.close()             → None
    registry.validate_startup()  → list[str]   (warnings)
    registry.health()            → dict
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from vector_store import LocalKnowledgeBase

logger = logging.getLogger("kb_registry")

_MAX_ARCHIVES = 3   # keep last N previous KB versions in the archive directory


class KBRegistry:
    """
    Process-level owner of the active Chroma clients.

    All access to LocalKnowledgeBase must go through this registry.
    Never create LocalKnowledgeBase instances directly in other modules —
    doing so bypasses the registry's lifecycle management and reintroduces
    the SQLite file-lock bugs this class was designed to prevent.
    """

    def __init__(self) -> None:
        self._lock:         threading.RLock          = threading.RLock()
        self._instance:     Optional["LocalKnowledgeBase"] = None
        self._active_path:  Optional[Path]           = None
        self._health:       dict                     = {"status": "uninitialized"}

    # ── Instance access ───────────────────────────────────────────────────────

    def get_instance(self) -> "LocalKnowledgeBase":
        """Return the active instance, creating it on the first call."""
        with self._lock:
            if self._instance is None:
                self._initialize()
            return self._instance

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def _initialize(self) -> None:
        """Create a new LocalKnowledgeBase at the current configured path."""
        from kb_config import get_kb_path
        path = get_kb_path()
        logger.info("KBRegistry: initializing at %s", path)
        from vector_store import LocalKnowledgeBase
        self._instance    = LocalKnowledgeBase(chroma_base_path=str(path))
        self._active_path = path
        self._health      = {"status": "ready", "path": str(path)}
        logger.info("KBRegistry: ready — %s", path)

    def _teardown(self) -> None:
        """
        Close all Chroma clients and release SQLite file handles.

        Must be called while holding self._lock.

        After this call:
          - self._instance is None
          - chromadb.SharedSystemClient cache is cleared
          - All SQLite WAL file handles held by Chroma are released
          - Directory renames via shutil.move are safe on Windows
        """
        if self._instance is None:
            return

        # Null out all lazy-cached Chroma store references on the instance
        self._instance.close()
        self._instance    = None
        self._active_path = None

        # Clear chromadb's SharedSystemClient cache.
        # This is what actually releases the SQLite WAL file handles on Windows:
        # chromadb.PersistentClient keeps connections in a process-wide
        # SharedSystemClient registry. Calling clear_system_cache() shuts down
        # all system components and closes every open SQLite connection.
        try:
            from chromadb.api.client import SharedSystemClient
            SharedSystemClient.clear_system_cache()
            logger.info("KBRegistry: chromadb system cache cleared — file handles released")
        except Exception as exc:
            logger.warning("KBRegistry: could not clear chromadb system cache: %s", exc)

        self._health = {"status": "closed"}
        logger.info("KBRegistry: teardown complete")

    def close(self) -> None:
        """Public close — tear down all clients."""
        with self._lock:
            self._teardown()

    def reload(self, new_path: Optional[str] = None) -> "LocalKnowledgeBase":
        """
        Close existing clients and open fresh ones.

        If new_path is provided, sets os.environ["KB_CHROMA_PATH"] first so that
        get_kb_path() picks up the new value on re-initialization.
        """
        with self._lock:
            if new_path:
                logger.info("KBRegistry: reload with new path: %s", new_path)
                os.environ["KB_CHROMA_PATH"] = new_path
            self._teardown()
            self._initialize()
            return self._instance

    # ── Atomic KB Publish ─────────────────────────────────────────────────────

    def publish(self, build_path: Path) -> dict:
        """
        Atomically replace the live KB with a newly completed build.

        This is the core operation that fixes the Windows file-lock bug:
        by closing Chroma clients first (releasing SQLite handles) and then
        renaming directories, the rename always succeeds regardless of whether
        app.py is running.

        Steps:
          1. Pre-validate build_path contains real embeddings
          2. Close all live Chroma clients  ← releases Windows SQLite locks
          3. Archive live/ → archive/YYYYMMDD_HHMMSS/
          4. Rename build/ → live/
          5. Open fresh Chroma clients at live/
          6. Merge back data_pipeline docs from archive (business_collection only)
          7. Post-validate the new live KB (rollback on failure)
          8. Rotate old archives (keep last _MAX_ARCHIVES)

        Returns:
            {"success": True,  "total_vectors": int, "collections": dict, "archive": str}
          or
            {"success": False, "stage": str, "error": str}
        """
        from kb_config import get_kb_path, get_kb_archive_path

        with self._lock:
            live_path    = get_kb_path()
            archive_root = get_kb_archive_path()
            stamp        = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_dest = archive_root / stamp

            archived = False
            promoted = False

            # Step 1: Pre-validate
            pre = self._validate_directory(build_path, "build")
            if not pre["valid"]:
                return {
                    "success": False,
                    "stage":   "pre_validate",
                    "error":   pre["error"],
                }
            logger.info(
                "KBRegistry.publish: pre-validated build — %d vectors, collections=%s",
                pre["total_vectors"], list(pre["collections"].keys()),
            )

            # Step 2: Close live clients (releases Windows SQLite file locks)
            logger.info("KBRegistry.publish: closing live clients")
            self._teardown()

            try:
                # Step 3: Archive live → archive/timestamp/
                if live_path.exists():
                    archive_root.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(live_path), str(archive_dest))
                    archived = True
                    logger.info("KBRegistry.publish: archived live → %s", archive_dest)

                # Step 4: Promote build → live
                live_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(build_path), str(live_path))
                promoted = True
                logger.info("KBRegistry.publish: promoted build → live (%s)", live_path)

                # Step 5: Open fresh clients at new live path
                self._initialize()

                # Step 6: Merge pipeline docs from archive back into live
                if archived:
                    self._merge_pipeline_docs(
                        archive_dest / "business_collection",
                        live_path    / "business_collection",
                    )

                # Step 7: Post-validate
                post = self._validate_directory(live_path, "live")
                if not post["valid"]:
                    raise RuntimeError(f"Post-validation failed: {post['error']}")

                pre_generated = (
                    pre["collections"].get("business_collection", 0)
                    + pre["collections"].get("technical_collection", 0)
                )
                if post["total_vectors"] < pre_generated * 0.90:
                    raise RuntimeError(
                        f"Vector count dropped after promote: "
                        f"expected ≥{pre_generated}, got {post['total_vectors']}"
                    )

                logger.info(
                    "KBRegistry.publish: SUCCESS — %d vectors active",
                    post["total_vectors"],
                )

                # Step 8: Rotate archives
                self._rotate_archives(archive_root)

                # Step 9: Post-rebuild content validation (Phase 8 — non-blocking)
                content_warnings = self._validate_collection_content()

                return {
                    "success":           True,
                    "total_vectors":     post["total_vectors"],
                    "collections":       post["collections"],
                    "archive":           str(archive_dest) if archived else None,
                    "content_warnings":  content_warnings,
                }

            except Exception as exc:
                logger.error("KBRegistry.publish: FAILED — %s", exc, exc_info=True)
                self._teardown()

                # Rollback: move bad live aside, restore from archive
                if promoted and live_path.exists():
                    err_path = build_path.parent / (build_path.name + f"_failed_{stamp}")
                    try:
                        shutil.move(str(live_path), str(err_path))
                        logger.info(
                            "KBRegistry.publish: moved bad promoted dir to %s", err_path
                        )
                    except Exception as rb_exc:
                        logger.error(
                            "KBRegistry.publish: could not move bad live: %s", rb_exc
                        )

                if archived and archive_dest.exists():
                    try:
                        shutil.move(str(archive_dest), str(live_path))
                        logger.info(
                            "KBRegistry.publish: rollback — restored live from archive"
                        )
                    except Exception as rb_exc:
                        logger.error(
                            "KBRegistry.publish: archive restore failed: %s", rb_exc
                        )

                # Re-initialize with whatever live looks like after rollback
                if live_path.exists():
                    try:
                        self._initialize()
                        logger.info(
                            "KBRegistry.publish: rollback — live KB re-initialized"
                        )
                    except Exception as init_exc:
                        logger.error(
                            "KBRegistry.publish: rollback re-init failed: %s", init_exc
                        )
                        self._health = {"status": "error", "error": str(exc)}

                return {"success": False, "stage": "publish", "error": str(exc)}

    # ── Pipeline doc merge ────────────────────────────────────────────────────

    def _merge_pipeline_docs(
        self, archive_biz_col: Path, live_biz_col: Path
    ) -> None:
        """
        Copy non-generated-document chunks from the archived business_collection
        back into the new live business_collection.

        These are documents uploaded via the data_pipeline (source_type ≠
        "generated_document") that must survive KB rebuilds. Reading embeddings
        directly from chromadb avoids the cost of re-embedding.
        """
        if not archive_biz_col.exists():
            return
        try:
            import chromadb as _cdb

            bak_client = _cdb.PersistentClient(path=str(archive_biz_col))
            bak_cols   = bak_client.list_collections()
            if not bak_cols:
                return
            bak_coll = bak_client.get_collection(bak_cols[0].name)

            all_data = bak_coll.get(include=["documents", "metadatas", "embeddings"])
            ids  = all_data.get("ids",       []) or []
            docs = all_data.get("documents", []) or []
            meta = all_data.get("metadatas", []) or []
            embs = all_data.get("embeddings")    or []

            pipeline = [
                (i, d, m, e if embs else None)
                for i, d, m, e in zip(
                    ids, docs, meta,
                    embs if embs else [None] * len(ids),
                )
                if not (m or {}).get("source_type") == "generated_document"
            ]
            if not pipeline:
                logger.info("KBRegistry: no pipeline docs in archive — nothing to merge")
                return

            logger.info(
                "KBRegistry: merging %d pipeline docs back into business_collection",
                len(pipeline),
            )

            live_client = _cdb.PersistentClient(path=str(live_biz_col))
            live_cols   = live_client.list_collections()
            if not live_cols:
                return
            live_coll = live_client.get_collection(live_cols[0].name)

            BATCH = 500
            for start in range(0, len(pipeline), BATCH):
                batch  = pipeline[start : start + BATCH]
                b_ids  = [x[0] for x in batch]
                b_docs = [x[1] for x in batch]
                b_meta = [x[2] for x in batch]
                b_embs = [x[3] for x in batch]
                if b_embs and b_embs[0] is not None:
                    live_coll.add(
                        ids=b_ids, documents=b_docs,
                        metadatas=b_meta, embeddings=b_embs,
                    )
                else:
                    live_coll.add(
                        ids=b_ids, documents=b_docs, metadatas=b_meta,
                    )

            logger.info("KBRegistry: pipeline doc merge complete")

        except Exception as exc:
            logger.warning(
                "KBRegistry: pipeline doc merge failed (non-fatal): %s", exc
            )

    # ── Validation ────────────────────────────────────────────────────────────

    def _validate_directory(self, path: Path, label: str = "") -> dict:
        """
        Validate a KB directory using direct SQLite reads — no Chroma clients needed.

        Returns:
            {"valid": True,  "total_vectors": int, "collections": {name: count}}
          or
            {"valid": False, "error": str}
        """
        import sqlite3

        if not path.exists():
            return {
                "valid": False,
                "error": f"{label} path does not exist: {path}",
            }

        # Phase 10: derive collection names from registry (no hard-coding needed)
        from kb_collection_registry import all_collection_names
        col_names = all_collection_names()
        collections: dict[str, int] = {}

        for col in col_names:
            db_file = path / col / "chroma.sqlite3"
            if not db_file.exists():
                continue
            try:
                conn  = sqlite3.connect(str(db_file), timeout=5)
                count = conn.execute(
                    "SELECT COUNT(*) FROM embeddings"
                ).fetchone()[0]
                conn.close()
                collections[col] = count
            except Exception as exc:
                return {
                    "valid": False,
                    "error": f"{label}/{col} SQLite read failed: {exc}",
                }

        total = sum(collections.values())
        generated_total = (
            collections.get("business_collection", 0)
            + collections.get("technical_collection", 0)
        )

        if generated_total == 0:
            return {
                "valid": False,
                "error": (
                    f"{label} has 0 vectors in business+technical collections "
                    f"(found: {collections!r})"
                ),
            }

        return {
            "valid":         True,
            "total_vectors": total,
            "collections":   collections,
        }

    def _validate_collection_content(self) -> list[str]:
        """
        Phase 8: post-rebuild content validation.

        Samples the top-N chunks from each collection and checks that
        none of the forbidden_content_terms from its CollectionSpec appear
        in the chunk text. Returns a list of warning strings (empty = clean).
        Non-blocking — never raises, never prevents KB from going live.
        """
        warnings: list[str] = []
        try:
            from kb_collection_registry import REGISTRY
            inst = self._instance
            if inst is None:
                return []
            for col_name, spec in REGISTRY.items():
                if not spec.forbidden_content_terms:
                    continue
                try:
                    store     = inst._resolve_store(col_name)
                    chroma_c  = store._collection
                    sample    = chroma_c.get(limit=200, include=["documents"]) or {}
                    docs      = sample.get("documents") or []
                    for doc in docs:
                        doc_lower = (doc or "").lower()
                        for term in spec.forbidden_content_terms:
                            if term.lower() in doc_lower:
                                msg = (
                                    f"[CONTENT VALIDATION] '{col_name}' contains "
                                    f"forbidden term '{term}' — possible collection pollution."
                                )
                                warnings.append(msg)
                                logger.warning(msg)
                                break   # one warning per doc is enough
                except Exception as e:
                    logger.debug("Content validation skipped for %s: %s", col_name, e)
        except Exception as exc:
            logger.warning("_validate_collection_content failed (non-fatal): %s", exc)
        if not warnings:
            logger.info("KBRegistry: content validation passed — no forbidden terms found")
        return warnings

    def validate_startup(self) -> list[str]:
        """
        Run on startup. Returns a list of warning / error strings.
        An empty list means the KB is healthy.

        Checks:
          - Stale build directory (previous kb_builder run that never committed)
          - Orphan sibling Chroma directories (leftover _bak dirs from failed commits)
          - Live KB missing or empty
        """
        from kb_config import get_kb_path, get_kb_build_path, get_kb_archive_path

        warnings:   list[str] = []
        live_path   = get_kb_path()
        build_path  = get_kb_build_path()
        archive_path = get_kb_archive_path()

        # ── Stale / orphan build directory ────────────────────────────────────
        if build_path.exists():
            val = self._validate_directory(build_path, "stale_build")
            if val["valid"]:
                warnings.append(
                    f"STALE BUILD DETECTED: {build_path} contains "
                    f"{val['total_vectors']} vectors from a previous kb_builder run "
                    f"that never committed. "
                    f"Run POST /api/v1/kb/commit-build to activate, or delete manually."
                )
            else:
                warnings.append(
                    f"ORPHAN BUILD DIRECTORY: {build_path} exists but contains no "
                    f"valid embeddings ({val['error']}). Safe to delete."
                )

        # ── Sibling Chroma directories (e.g. _bak leftover from failed commit) ─
        if live_path.parent.exists():
            for sibling in sorted(live_path.parent.iterdir()):
                if sibling in (live_path, build_path, archive_path):
                    continue
                if not sibling.is_dir():
                    continue
                if any(sibling.rglob("chroma.sqlite3")):
                    warnings.append(
                        f"EXTRA CHROMA DIRECTORY: {sibling} is not the active KB "
                        f"and not the build/archive directory. May be a leftover _bak "
                        f"from a failed commit. Inspect and delete if safe."
                    )

        # ── Live KB health ─────────────────────────────────────────────────────
        if live_path.exists():
            val = self._validate_directory(live_path, "live")
            if not val["valid"]:
                warnings.append(
                    f"ACTIVE KB HAS NO VALID DATA: {val['error']}. "
                    f"Run 'python kb_builder.py' to rebuild."
                )
        else:
            warnings.append(
                f"ACTIVE KB DIRECTORY MISSING: {live_path}. "
                f"Run 'python kb_builder.py' to build the knowledge base."
            )

        return warnings

    # ── Archive rotation ──────────────────────────────────────────────────────

    def _rotate_archives(self, archive_root: Path) -> None:
        """Remove oldest archives, keeping at most _MAX_ARCHIVES."""
        if not archive_root.exists():
            return
        archives = sorted(p for p in archive_root.iterdir() if p.is_dir())
        while len(archives) > _MAX_ARCHIVES:
            oldest = archives.pop(0)
            try:
                shutil.rmtree(str(oldest))
                logger.info("KBRegistry: removed old archive: %s", oldest)
            except Exception as exc:
                logger.warning(
                    "KBRegistry: archive cleanup failed for %s: %s", oldest, exc
                )

    # ── Health ────────────────────────────────────────────────────────────────

    def health(self) -> dict:
        with self._lock:
            h = dict(self._health)
            h["active_path"]    = str(self._active_path) if self._active_path else None
            h["instance_alive"] = self._instance is not None
        return h


# ── Process-level registry singleton ─────────────────────────────────────────

_registry_lock: threading.Lock = threading.Lock()
_registry:      Optional[KBRegistry] = None


def get_registry() -> KBRegistry:
    """Return the process-level KBRegistry singleton."""
    global _registry
    if _registry is not None:
        return _registry
    with _registry_lock:
        if _registry is None:
            _registry = KBRegistry()
    return _registry


def get_kb_instance() -> "LocalKnowledgeBase":
    """
    Backward-compatible accessor.

    All existing code that calls get_kb_instance() continues to work unchanged.
    Internally delegates to get_registry().get_instance().
    """
    return get_registry().get_instance()


def reset_kb_instance() -> None:
    """
    For unit tests only — tears down the registry completely so each test
    starts with a fresh state.

    NEVER call in production code.
    """
    global _registry
    with _registry_lock:
        if _registry is not None:
            _registry.close()
            _registry = None
    logger.warning("kb_registry: singleton reset (for tests only)")
