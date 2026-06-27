"""
agents/investigation_blackboard.py — Investigation Blackboard (Phase 13).

Design contract:
  - Agents write ONLY to their designated section(s) of the blackboard.
  - Agents read ONLY the blackboard, never another agent's state bag.
  - Coordinator reads the full board; agents read only their input sections.
  - Blackboard is stored as investigation_blackboard in InvestigationState (JSON dict).
  - All writes are append-only with author + timestamp — full audit trail.

Section ownership:
  facts          ← Business_Analyst, Technical_Analyst, Support_Analyst
  evidence       ← Evidence_Collector
  hypotheses     ← Root_Cause_Analyzer
  questions      ← Coordinator (ONLY component that generates questions)
  missing_context← Evidence_Collector, Root_Cause_Analyzer
  decisions      ← Coordinator (plan decisions, validation outcomes)
  plans          ← InvestigationPlanner / Coordinator
  reports        ← Reporter
  metrics        ← InvestigationMetrics
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional


# =============================================================================
# BLACKBOARD ENTRY — atomic write unit
# =============================================================================

@dataclass
class BlackboardEntry:
    """One atomic entry written by one author to one section."""

    entry_id:   str
    section:    str   # "facts" | "evidence" | "hypotheses" | "questions" | ...
    author:     str   # "Business_Analyst" | "Coordinator" | "Evidence_Collector" | ...
    content:    Any   # str, dict, list — depends on section
    confidence: float = 1.0
    tags:       list[str] = field(default_factory=list)
    timestamp:  float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id":   self.entry_id,
            "section":    self.section,
            "author":     self.author,
            "content":    self.content,
            "confidence": self.confidence,
            "tags":       self.tags,
            "timestamp":  self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BlackboardEntry":
        return cls(
            entry_id=d.get("entry_id", str(uuid.uuid4())[:8]),
            section=d["section"],
            author=d["author"],
            content=d["content"],
            confidence=float(d.get("confidence", 1.0)),
            tags=list(d.get("tags", [])),
            timestamp=float(d.get("timestamp", time.time())),
        )


# =============================================================================
# SECTION DEFINITIONS — what goes where
# =============================================================================

# All valid sections and which authors are allowed to write to them
_SECTION_OWNERS: dict[str, frozenset[str]] = {
    "facts":           frozenset({
        "Business_Analyst", "Technical_Analyst", "Support_Analyst",
        "Architecture_Analyst", "Security_Analyst", "Performance_Analyst",
        "Compliance_Analyst",
    }),
    "evidence":        frozenset({"Evidence_Collector"}),
    "hypotheses":      frozenset({"Root_Cause_Analyzer"}),
    "questions":       frozenset({"Coordinator"}),
    "missing_context": frozenset({"Evidence_Collector", "Root_Cause_Analyzer", "Coordinator"}),
    "decisions":       frozenset({"Coordinator"}),
    "plans":           frozenset({"Coordinator", "InvestigationPlanner"}),
    "reports":         frozenset({"Reporter"}),
    "metrics":         frozenset({"InvestigationMetrics", "Coordinator"}),
}

VALID_SECTIONS = frozenset(_SECTION_OWNERS.keys())


# =============================================================================
# BLACKBOARD
# =============================================================================

class InvestigationBlackboard:
    """
    Structured shared memory for one investigation.

    Usage:
        board = InvestigationBlackboard(investigation_id="INV-001")
        board.write("facts", author="Business_Analyst", content={"area": "Order", ...})
        board.write("evidence", author="Evidence_Collector", content=evidence_list)

        facts = board.read("facts")
        all_facts_text = board.read_as_text("facts")
        state_dict = board.to_dict()   # serialize to state
    """

    def __init__(self, investigation_id: str = ""):
        self._id = investigation_id or str(uuid.uuid4())[:8]
        self._entries: list[BlackboardEntry] = []

    # ── Write ─────────────────────────────────────────────────────────────────

    def write(
        self,
        section:    str,
        author:     str,
        content:    Any,
        confidence: float       = 1.0,
        tags:       list[str]   = (),
        enforce_ownership: bool = False,
    ) -> str:
        """
        Write an entry to a blackboard section.  Returns the entry_id.

        When enforce_ownership=True, raises PermissionError if author is not
        a registered owner of the section.
        """
        if section not in VALID_SECTIONS:
            raise ValueError(f"Unknown blackboard section '{section}'. Valid: {sorted(VALID_SECTIONS)}")

        if enforce_ownership:
            allowed = _SECTION_OWNERS.get(section, frozenset())
            if author not in allowed:
                raise PermissionError(
                    f"'{author}' is not allowed to write to section '{section}'. "
                    f"Allowed authors: {sorted(allowed)}"
                )

        entry = BlackboardEntry(
            entry_id=f"{section[:3].upper()}-{str(uuid.uuid4())[:6]}",
            section=section,
            author=author,
            content=content,
            confidence=confidence,
            tags=list(tags),
        )
        self._entries.append(entry)
        return entry.entry_id

    # ── Read ──────────────────────────────────────────────────────────────────

    def read(
        self,
        section:       str,
        author_filter: Optional[str]  = None,
        min_confidence: float         = 0.0,
        tag_filter:    Optional[str]  = None,
    ) -> list[BlackboardEntry]:
        """Return all entries in a section, optionally filtered."""
        return [
            e for e in self._entries
            if e.section == section
            and (author_filter is None or e.author == author_filter)
            and e.confidence >= min_confidence
            and (tag_filter is None or tag_filter in e.tags)
        ]

    def read_content(
        self,
        section:        str,
        author_filter:  Optional[str] = None,
        min_confidence: float         = 0.0,
    ) -> list[Any]:
        """Return the raw content values from a section (most common access pattern)."""
        return [e.content for e in self.read(section, author_filter, min_confidence)]

    def read_as_text(
        self,
        section:       str,
        max_chars:     int  = 4000,
        author_filter: Optional[str] = None,
    ) -> str:
        """Flatten a section's entries to a text string suitable for LLM prompts."""
        import json as _json

        entries = self.read(section, author_filter)
        if not entries:
            return f"[{section}: empty]"

        parts = []
        total = 0
        for e in entries:
            if isinstance(e.content, str):
                text = e.content
            elif isinstance(e.content, (dict, list)):
                text = _json.dumps(e.content, ensure_ascii=False)[:1000]
            else:
                text = str(e.content)

            line = f"[{e.author} | conf={e.confidence:.2f}] {text}"
            if total + len(line) > max_chars:
                parts.append(f"… (+{len(entries)-len(parts)} more entries)")
                break
            parts.append(line)
            total += len(line)

        return "\n".join(parts)

    def all_sections_text(self, max_chars_per_section: int = 2000) -> str:
        """Full board as text — for coordinator prompts."""
        parts = []
        for section in sorted(VALID_SECTIONS):
            entries = self.read(section)
            if entries:
                parts.append(f"=== {section.upper()} ===")
                parts.append(self.read_as_text(section, max_chars=max_chars_per_section))
        return "\n\n".join(parts) if parts else "[Blackboard: empty]"

    # ── Queries ───────────────────────────────────────────────────────────────

    def has_section(self, section: str) -> bool:
        return any(e.section == section for e in self._entries)

    def entry_count(self, section: Optional[str] = None) -> int:
        if section:
            return sum(1 for e in self._entries if e.section == section)
        return len(self._entries)

    def authors(self, section: Optional[str] = None) -> list[str]:
        return sorted({
            e.author for e in self._entries
            if section is None or e.section == section
        })

    def high_confidence_facts(self, threshold: float = 0.8) -> list[BlackboardEntry]:
        return self.read("facts", min_confidence=threshold)

    def open_questions(self) -> list[str]:
        """Return flat list of question strings from the questions section."""
        questions: list[str] = []
        for e in self.read("questions"):
            c = e.content
            if isinstance(c, str):
                questions.append(c)
            elif isinstance(c, list):
                questions.extend(str(q) for q in c)
            elif isinstance(c, dict):
                q = c.get("question") or c.get("text") or str(c)
                questions.append(str(q))
        return questions

    def unresolved_missing_context(self) -> list[dict]:
        """Return missing_context entries that have no corresponding evidence."""
        evidence_texts = {
            str(e.content).lower()
            for e in self.read("evidence")
        }
        result = []
        for e in self.read("missing_context"):
            c = e.content
            label = (c.get("description", "") if isinstance(c, dict) else str(c)).lower()
            if not any(label[:30] in ev for ev in evidence_texts):
                result.append({"author": e.author, "content": c, "confidence": e.confidence})
        return result

    # ── Section iterator ──────────────────────────────────────────────────────

    def iter_entries(self, section: Optional[str] = None) -> Iterator[BlackboardEntry]:
        for e in self._entries:
            if section is None or e.section == section:
                yield e

    # ── Summary for dashboard ─────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        section_counts = {}
        for s in VALID_SECTIONS:
            cnt = self.entry_count(s)
            if cnt:
                section_counts[s] = cnt
        return {
            "investigation_id": self._id,
            "total_entries":    len(self._entries),
            "sections":         section_counts,
            "authors":          self.authors(),
            "open_questions":   len(self.open_questions()),
            "missing_context":  len(self.unresolved_missing_context()),
        }

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable dict for storage in InvestigationState.investigation_blackboard."""
        return {
            "investigation_id": self._id,
            "entries": [e.to_dict() for e in self._entries],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InvestigationBlackboard":
        board = cls(investigation_id=data.get("investigation_id", ""))
        for entry_dict in data.get("entries", []):
            try:
                board._entries.append(BlackboardEntry.from_dict(entry_dict))
            except Exception:
                pass  # skip malformed entries on deserialization
        return board

    def __repr__(self) -> str:
        return (
            f"InvestigationBlackboard(id={self._id!r}, "
            f"entries={len(self._entries)}, "
            f"sections={sorted({e.section for e in self._entries})})"
        )


# =============================================================================
# CONVENIENCE HELPERS — for agents that write structured content
# =============================================================================

def write_facts(
    board:      InvestigationBlackboard,
    author:     str,
    findings:   list[dict],
    risks:      list[dict],
    confidence: float = 0.8,
) -> None:
    """Helper for analyst nodes: write findings + risks as structured facts."""
    if findings:
        board.write(
            "facts", author=author,
            content={"type": "findings", "items": findings},
            confidence=confidence,
            tags=["findings"],
        )
    if risks:
        board.write(
            "facts", author=author,
            content={"type": "risks", "items": risks},
            confidence=confidence,
            tags=["risks"],
        )


def write_evidence(
    board:        InvestigationBlackboard,
    evidence_list: list[dict],
    score:        float = 0.5,
) -> None:
    """Helper for Evidence_Collector: write evidence batch + overall score."""
    board.write(
        "evidence", author="Evidence_Collector",
        content={"items": evidence_list, "score": score},
        confidence=score,
        tags=["evidence_batch"],
    )


def write_hypotheses(
    board:       InvestigationBlackboard,
    candidates:  list[dict],
    confidence:  float = 0.6,
) -> None:
    """Helper for Root_Cause_Analyzer: write candidate hypotheses."""
    board.write(
        "hypotheses", author="Root_Cause_Analyzer",
        content=candidates,
        confidence=confidence,
        tags=["candidates"],
    )


def extract_facts_for_agent(
    board:      InvestigationBlackboard,
    requesting_agent: str,
    max_chars:  int = 3000,
) -> str:
    """
    Return facts section as text for an agent to read as its input context.
    Does NOT include the requesting agent's own facts (to avoid circular reads).
    """
    entries = [e for e in board.read("facts") if e.author != requesting_agent]
    if not entries:
        return "[facts: none yet]"

    import json as _json
    parts = []
    total = 0
    for e in entries:
        c = e.content
        text = _json.dumps(c, ensure_ascii=False)[:500] if isinstance(c, (dict, list)) else str(c)
        line = f"[{e.author}] {text}"
        if total + len(line) > max_chars:
            break
        parts.append(line)
        total += len(line)
    return "\n".join(parts)
