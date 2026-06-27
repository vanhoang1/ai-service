"""
agents/investigation_memory.py — Investigation Memory (Phase 15).

Design contract:
  - After each investigation, coordinator stores the outcome in memory.
  - Before dispatching, coordinator queries memory for similar past investigations.
  - Memory is SQLite-backed (same pattern as semantic_cache.py).
  - Similarity = entity overlap (Jaccard) + category match.
  - Memory is read-only during investigation — written only at completion.

DB location: data/investigation_memory.db (configurable via INVESTIGATION_MEMORY_DB env var)
"""

from __future__ import annotations

import json as _json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger("investigation_memory")

_DEFAULT_DB = str(
    Path(os.getenv("INVESTIGATION_MEMORY_DB", "data/investigation_memory.db")).resolve()
)


# =============================================================================
# DATA MODEL
# =============================================================================

@dataclass
class InvestigationRecord:
    """One completed investigation stored in memory."""

    investigation_id:   str
    category:           str
    entity_pattern:     list[str]    # key entities extracted from email
    root_causes:        list[dict]   # verified root causes (summary)
    fix_suggestions:    list[str]    # extracted fix suggestions
    components_affected: list[str]  # confirmed KB components
    confidence:         float        # overall investigation confidence
    outcome:            str          # "resolved" | "escalated" | "partial" | "unknown"
    investigation_score: int         # global_reviewer score 0–100
    duration_seconds:   float        # total investigation wall-clock time
    summary:            str          # one-paragraph executive summary
    created_at:         float        = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "investigation_id":    self.investigation_id,
            "category":            self.category,
            "entity_pattern":      self.entity_pattern,
            "root_causes":         self.root_causes,
            "fix_suggestions":     self.fix_suggestions,
            "components_affected": self.components_affected,
            "confidence":          self.confidence,
            "outcome":             self.outcome,
            "investigation_score": self.investigation_score,
            "duration_seconds":    self.duration_seconds,
            "summary":             self.summary,
            "created_at":          self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "InvestigationRecord":
        return cls(
            investigation_id=d["investigation_id"],
            category=d.get("category", ""),
            entity_pattern=list(d.get("entity_pattern", [])),
            root_causes=list(d.get("root_causes", [])),
            fix_suggestions=list(d.get("fix_suggestions", [])),
            components_affected=list(d.get("components_affected", [])),
            confidence=float(d.get("confidence", 0.0)),
            outcome=d.get("outcome", "unknown"),
            investigation_score=int(d.get("investigation_score", 0)),
            duration_seconds=float(d.get("duration_seconds", 0.0)),
            summary=d.get("summary", ""),
            created_at=float(d.get("created_at", time.time())),
        )


@dataclass
class MemoryMatch:
    """A past investigation that matches the current query."""

    record:           InvestigationRecord
    similarity_score: float    # 0.0–1.0
    shared_entities:  list[str]
    same_category:    bool

    def to_context_text(self) -> str:
        """Format as text for coordinator prompt context."""
        rc_text = "; ".join(
            rc.get("cause", str(rc))[:120] for rc in self.record.root_causes[:3]
        )
        fix_text = "; ".join(self.record.fix_suggestions[:3])
        return (
            f"[Past Investigation {self.record.investigation_id}] "
            f"Category: {self.record.category} | "
            f"Similarity: {self.similarity_score:.2f} | "
            f"Shared: {', '.join(self.shared_entities[:5])} | "
            f"Root causes: {rc_text} | "
            f"Fixes: {fix_text} | "
            f"Outcome: {self.record.outcome} (score={self.record.investigation_score})"
        )


# =============================================================================
# INVESTIGATION MEMORY
# =============================================================================

class InvestigationMemory:
    """
    SQLite-backed store of past investigation outcomes.

    Thread-safe: each operation opens its own connection (WAL mode).

    Usage:
        memory = InvestigationMemory()
        memory.store(record)
        matches = memory.find_similar(entities=["OrderService", "Barcode"], category="bug_report")
        context_text = "\\n".join(m.to_context_text() for m in matches)
    """

    def __init__(self, db_path: str = _DEFAULT_DB) -> None:
        self._db_path = db_path
        self._ensure_db()

    def _ensure_db(self) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;

                CREATE TABLE IF NOT EXISTS investigations (
                    investigation_id   TEXT PRIMARY KEY,
                    category           TEXT NOT NULL,
                    entity_pattern     TEXT NOT NULL,    -- JSON array
                    root_causes        TEXT NOT NULL,    -- JSON array
                    fix_suggestions    TEXT NOT NULL,    -- JSON array
                    components_affected TEXT NOT NULL,   -- JSON array
                    confidence         REAL  NOT NULL DEFAULT 0,
                    outcome            TEXT  NOT NULL DEFAULT 'unknown',
                    investigation_score INTEGER NOT NULL DEFAULT 0,
                    duration_seconds   REAL  NOT NULL DEFAULT 0,
                    summary            TEXT  NOT NULL DEFAULT '',
                    created_at         REAL  NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_investigations_category
                    ON investigations(category);
                CREATE INDEX IF NOT EXISTS idx_investigations_created_at
                    ON investigations(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_investigations_outcome
                    ON investigations(outcome);
            """)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Write ─────────────────────────────────────────────────────────────────

    def store(self, record: InvestigationRecord) -> None:
        """Store or update an investigation record."""
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO investigations
                  (investigation_id, category, entity_pattern, root_causes,
                   fix_suggestions, components_affected, confidence, outcome,
                   investigation_score, duration_seconds, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.investigation_id,
                    record.category,
                    _json.dumps(record.entity_pattern, ensure_ascii=False),
                    _json.dumps(record.root_causes, ensure_ascii=False),
                    _json.dumps(record.fix_suggestions, ensure_ascii=False),
                    _json.dumps(record.components_affected, ensure_ascii=False),
                    record.confidence,
                    record.outcome,
                    record.investigation_score,
                    record.duration_seconds,
                    record.summary,
                    record.created_at,
                ),
            )
        logger.info("Stored investigation %s (outcome=%s)", record.investigation_id, record.outcome)

    # ── Read ──────────────────────────────────────────────────────────────────

    def find_similar(
        self,
        entities:     list[str],
        category:     str        = "",
        top_k:        int        = 3,
        min_similarity: float    = 0.1,
        max_age_days: int        = 90,
    ) -> list[MemoryMatch]:
        """
        Find past investigations with overlapping entities.

        Similarity = Jaccard(entities, record.entity_pattern) * category_boost.
        Returns up to top_k matches sorted by similarity descending.
        """
        entity_set = {e.lower().strip() for e in entities if e}
        if not entity_set:
            return []

        cutoff = time.time() - max_age_days * 86400
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM investigations
                WHERE created_at >= ?
                ORDER BY created_at DESC
                LIMIT 200
                """,
                (cutoff,),
            ).fetchall()

        matches: list[MemoryMatch] = []
        for row in rows:
            record  = self._row_to_record(row)
            pat_set = {e.lower().strip() for e in record.entity_pattern if e}

            if not pat_set:
                continue

            intersection = entity_set & pat_set
            union        = entity_set | pat_set
            jaccard      = len(intersection) / len(union) if union else 0.0

            # Category match boosts similarity by 20%
            cat_boost = 1.2 if category and record.category == category else 1.0
            score     = min(1.0, jaccard * cat_boost)

            if score < min_similarity:
                continue

            matches.append(MemoryMatch(
                record=record,
                similarity_score=round(score, 4),
                shared_entities=sorted(intersection),
                same_category=(record.category == category),
            ))

        matches.sort(key=lambda m: m.similarity_score, reverse=True)
        return matches[:top_k]

    def get_by_component(
        self,
        component: str,
        top_k:     int = 5,
    ) -> list[InvestigationRecord]:
        """Return investigations that mention a specific component."""
        like = f'%{component.lower()}%'
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM investigations
                WHERE LOWER(components_affected) LIKE ?
                   OR LOWER(entity_pattern) LIKE ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (like, like, top_k),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_by_id(self, investigation_id: str) -> Optional[InvestigationRecord]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM investigations WHERE investigation_id = ?",
                (investigation_id,),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def get_recent(self, limit: int = 10, category: str = "") -> list[InvestigationRecord]:
        with self._conn() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM investigations WHERE category = ? ORDER BY created_at DESC LIMIT ?",
                    (category, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM investigations ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_by_outcome(self, outcome: str, limit: int = 20) -> list[InvestigationRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM investigations WHERE outcome = ? ORDER BY created_at DESC LIMIT ?",
                (outcome, limit),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    # ── Analytics ─────────────────────────────────────────────────────────────

    def summary_stats(self) -> dict[str, Any]:
        """Dashboard-ready statistics."""
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM investigations").fetchone()[0]
            by_category = dict(conn.execute(
                "SELECT category, COUNT(*) FROM investigations GROUP BY category"
            ).fetchall())
            by_outcome = dict(conn.execute(
                "SELECT outcome, COUNT(*) FROM investigations GROUP BY outcome"
            ).fetchall())
            avg_score = conn.execute(
                "SELECT AVG(investigation_score) FROM investigations WHERE investigation_score > 0"
            ).fetchone()[0] or 0.0
            avg_duration = conn.execute(
                "SELECT AVG(duration_seconds) FROM investigations WHERE duration_seconds > 0"
            ).fetchone()[0] or 0.0

        return {
            "total_investigations": total,
            "by_category":          by_category,
            "by_outcome":           by_outcome,
            "avg_score":            round(float(avg_score), 1),
            "avg_duration_seconds": round(float(avg_duration), 1),
        }

    def frequent_components(self, top_k: int = 10) -> list[tuple[str, int]]:
        """Return (component, count) pairs for most frequently appearing components."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT components_affected FROM investigations"
            ).fetchall()

        counts: dict[str, int] = {}
        for row in rows:
            try:
                components = _json.loads(row[0])
                for c in components:
                    c = str(c).strip()
                    if c:
                        counts[c] = counts.get(c, 0) + 1
            except Exception:
                pass

        return sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> InvestigationRecord:
        d = dict(row)
        for json_field in ("entity_pattern", "root_causes", "fix_suggestions", "components_affected"):
            try:
                d[json_field] = _json.loads(d[json_field])
            except Exception:
                d[json_field] = []
        return InvestigationRecord.from_dict(d)


# =============================================================================
# CONVENIENCE — build record from InvestigationState
# =============================================================================

def record_from_state(state: dict[str, Any], duration_seconds: float = 0.0) -> InvestigationRecord:
    """
    Build an InvestigationRecord from a completed InvestigationState dict.
    Safe: all fields are optional; defaults used for missing keys.
    """
    verified_rcs = state.get("verified_root_causes") or state.get("candidate_root_causes") or []
    # Slim down root_causes for storage — keep cause + confidence + fix_suggestion
    slim_rcs = [
        {
            "cause":         rc.get("cause", "")[:200],
            "confidence":    rc.get("confidence", 0.0),
            "fix_suggestion": rc.get("fix_suggestion", "")[:200],
            "category":      rc.get("category", ""),
        }
        for rc in verified_rcs[:5]
    ]

    fix_suggestions = [
        rc.get("fix_suggestion", "")
        for rc in verified_rcs
        if rc.get("fix_suggestion")
    ]

    entity_pattern = list(set(
        (state.get("known_components") or state.get("known_objects") or []) +
        (state.get("unknown_components") or state.get("unknown_objects") or [])
    ))[:20]

    components = list(set(
        (state.get("affected_modules") or []) +
        (state.get("architecture_components") or [])
    ))[:15]

    return InvestigationRecord(
        investigation_id=state.get("investigation_id") or str(uuid.uuid4())[:8],
        category=state.get("email_category", "unknown"),
        entity_pattern=entity_pattern,
        root_causes=slim_rcs,
        fix_suggestions=[f[:200] for f in fix_suggestions[:5]],
        components_affected=components,
        confidence=float((state.get("confidence") or {}).get("overall", 0.0)),
        outcome=_determine_outcome(state),
        investigation_score=int(state.get("review_score") or 0),
        duration_seconds=duration_seconds,
        summary=str(state.get("final_report") or "")[:500],
    )


def _determine_outcome(state: dict[str, Any]) -> str:
    status = state.get("investigation_status", "")
    if status == "escalated":
        return "escalated"
    if state.get("verified_root_causes"):
        return "resolved"
    if state.get("candidate_root_causes"):
        return "partial"
    return "unknown"


# =============================================================================
# MODULE-LEVEL SINGLETON
# =============================================================================

_memory_instance: Optional[InvestigationMemory] = None


def get_investigation_memory() -> InvestigationMemory:
    """Return the module-level singleton InvestigationMemory instance."""
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = InvestigationMemory()
    return _memory_instance
