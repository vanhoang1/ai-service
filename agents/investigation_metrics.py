"""
agents/investigation_metrics.py — Investigation Metrics Pipeline (Phase 18).

Design contract:
  - Every investigation stage has: start / finish / elapsed / tokens / retrieval / confidence.
  - Metrics are append-only — never overwrite a completed stage record.
  - Stored as investigation_metrics in InvestigationState (JSON dict).
  - Dashboard can replay an investigation from the timeline.
  - Coordinator calls start_stage() before dispatching; finish_stage() after merge.

Stages (in rough chronological order for one investigation):
  planning     — coordinator init: classify email, extract entities, KB retrieval
  dispatch     — coordinator picks next step and dispatches to an agent
  execution    — agent node running (business/technical/support/evidence/root_cause)
  waiting      — waiting for parallel agents to converge
  retry        — coordinator triggered a retry of an agent
  merge        — coordinator merging agent output into state
  review       — global_reviewer scoring
  human        — human_review escalation
  complete     — investigation finished (approved or escalated)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


# =============================================================================
# STAGE ENUM
# =============================================================================

class InvestigationStage:
    PLANNING   = "planning"
    DISPATCH   = "dispatch"
    EXECUTION  = "execution"
    WAITING    = "waiting"
    RETRY      = "retry"
    MERGE      = "merge"
    REVIEW     = "review"
    HUMAN      = "human"
    COMPLETE   = "complete"

    ALL = frozenset({
        "planning", "dispatch", "execution", "waiting",
        "retry", "merge", "review", "human", "complete",
    })


# =============================================================================
# METRIC RECORD
# =============================================================================

@dataclass
class StageMetric:
    """One atomic measurement for one investigation stage."""

    metric_id:       str
    stage:           str            # from InvestigationStage
    agent:           str            # "Business_Analyst" | "Coordinator" | "Evidence_Collector" | …
    capability:      str            # capability name (if known)
    start:           float          # epoch seconds
    finish:          Optional[float] = None
    elapsed:         Optional[float] = None  # seconds
    tokens_in:       int   = 0
    tokens_out:      int   = 0
    tokens_total:    int   = 0
    retrieval_count: int   = 0      # KB queries issued
    retrieval_hits:  int   = 0      # results with score > threshold
    confidence:      Optional[float] = None
    status:          str  = "started"  # "started" | "completed" | "failed" | "skipped"
    error:           str  = ""
    metadata:        dict = field(default_factory=dict)

    def finish_now(
        self,
        tokens_in:       int   = 0,
        tokens_out:      int   = 0,
        retrieval_count: int   = 0,
        retrieval_hits:  int   = 0,
        confidence:      Optional[float] = None,
        status:          str   = "completed",
        error:           str   = "",
        metadata:        Optional[dict] = None,
    ) -> None:
        self.finish          = time.time()
        self.elapsed         = round(self.finish - self.start, 3)
        self.tokens_in       = tokens_in
        self.tokens_out      = tokens_out
        self.tokens_total    = tokens_in + tokens_out
        self.retrieval_count = retrieval_count
        self.retrieval_hits  = retrieval_hits
        self.confidence      = confidence
        self.status          = status
        self.error           = error
        if metadata:
            self.metadata.update(metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id":       self.metric_id,
            "stage":           self.stage,
            "agent":           self.agent,
            "capability":      self.capability,
            "start":           self.start,
            "finish":          self.finish,
            "elapsed":         self.elapsed,
            "tokens_in":       self.tokens_in,
            "tokens_out":      self.tokens_out,
            "tokens_total":    self.tokens_total,
            "retrieval_count": self.retrieval_count,
            "retrieval_hits":  self.retrieval_hits,
            "confidence":      self.confidence,
            "status":          self.status,
            "error":           self.error,
            "metadata":        self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StageMetric":
        return cls(
            metric_id=d.get("metric_id", str(uuid.uuid4())[:8]),
            stage=d["stage"],
            agent=d.get("agent", ""),
            capability=d.get("capability", ""),
            start=float(d.get("start", 0)),
            finish=d.get("finish"),
            elapsed=d.get("elapsed"),
            tokens_in=int(d.get("tokens_in", 0)),
            tokens_out=int(d.get("tokens_out", 0)),
            tokens_total=int(d.get("tokens_total", 0)),
            retrieval_count=int(d.get("retrieval_count", 0)),
            retrieval_hits=int(d.get("retrieval_hits", 0)),
            confidence=d.get("confidence"),
            status=d.get("status", "completed"),
            error=d.get("error", ""),
            metadata=dict(d.get("metadata", {})),
        )


# =============================================================================
# METRICS CONTAINER
# =============================================================================

class InvestigationMetrics:
    """
    Metrics collector for one investigation.

    Usage:
        metrics = InvestigationMetrics("INV-001")

        # Coordinator init
        m1 = metrics.start_stage(InvestigationStage.PLANNING, agent="Coordinator")
        # … do planning …
        metrics.finish_stage(m1, tokens_in=500, tokens_out=200, retrieval_count=3)

        # Agent dispatch
        m2 = metrics.start_stage(InvestigationStage.DISPATCH, agent="Coordinator",
                                   capability="business_analysis")
        metrics.finish_stage(m2)

        # Agent execution
        m3 = metrics.start_stage(InvestigationStage.EXECUTION, agent="Business_Analyst",
                                   capability="business_analysis")
        metrics.finish_stage(m3, tokens_in=800, tokens_out=600, confidence=0.85)

        # Serialize into state
        state_dict = metrics.to_dict()
    """

    def __init__(self, investigation_id: str = "") -> None:
        self._id = investigation_id or str(uuid.uuid4())[:8]
        self._records: list[StageMetric] = []
        self._active: dict[str, StageMetric] = {}  # metric_id → record

    # ── Write ─────────────────────────────────────────────────────────────────

    def start_stage(
        self,
        stage:      str,
        agent:      str = "",
        capability: str = "",
        metadata:   Optional[dict] = None,
    ) -> str:
        """Start a stage measurement. Returns metric_id to pass to finish_stage."""
        mid = f"MET-{str(uuid.uuid4())[:6]}"
        rec = StageMetric(
            metric_id=mid,
            stage=stage,
            agent=agent,
            capability=capability,
            start=time.time(),
            metadata=metadata or {},
        )
        self._records.append(rec)
        self._active[mid] = rec
        return mid

    def finish_stage(
        self,
        metric_id:       str,
        tokens_in:       int   = 0,
        tokens_out:      int   = 0,
        retrieval_count: int   = 0,
        retrieval_hits:  int   = 0,
        confidence:      Optional[float] = None,
        status:          str   = "completed",
        error:           str   = "",
        metadata:        Optional[dict] = None,
    ) -> Optional[StageMetric]:
        """Finish a stage. Returns the completed record, or None if metric_id unknown."""
        rec = self._active.pop(metric_id, None)
        if rec is None:
            return None
        rec.finish_now(
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            retrieval_count=retrieval_count,
            retrieval_hits=retrieval_hits,
            confidence=confidence,
            status=status,
            error=error,
            metadata=metadata,
        )
        return rec

    def record_instant(
        self,
        stage:      str,
        agent:      str   = "",
        capability: str   = "",
        tokens_in:  int   = 0,
        tokens_out: int   = 0,
        status:     str   = "completed",
        confidence: Optional[float] = None,
        metadata:   Optional[dict]  = None,
    ) -> StageMetric:
        """Record a stage that has already completed (convenience for post-hoc recording)."""
        mid = self.start_stage(stage, agent, capability, metadata)
        self.finish_stage(
            mid,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            confidence=confidence,
            status=status,
        )
        return self._records[-1]

    # ── Read ──────────────────────────────────────────────────────────────────

    def by_stage(self, stage: str) -> list[StageMetric]:
        return [r for r in self._records if r.stage == stage]

    def by_agent(self, agent: str) -> list[StageMetric]:
        return [r for r in self._records if r.agent == agent]

    def by_capability(self, capability: str) -> list[StageMetric]:
        return [r for r in self._records if r.capability == capability]

    def failed_stages(self) -> list[StageMetric]:
        return [r for r in self._records if r.status == "failed"]

    def retries(self) -> list[StageMetric]:
        return [r for r in self._records if r.stage == InvestigationStage.RETRY]

    # ── Summary ───────────────────────────────────────────────────────────────

    def total_tokens(self) -> int:
        return sum(r.tokens_total for r in self._records)

    def total_elapsed(self) -> float:
        """Wall-clock from first stage start to last stage finish."""
        starts  = [r.start for r in self._records]
        finishes = [r.finish for r in self._records if r.finish]
        if not starts or not finishes:
            return 0.0
        return round(max(finishes) - min(starts), 3)

    def total_retrievals(self) -> int:
        return sum(r.retrieval_count for r in self._records)

    def per_stage_summary(self) -> dict[str, dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for stage in InvestigationStage.ALL:
            recs = self.by_stage(stage)
            if not recs:
                continue
            summary[stage] = {
                "count":         len(recs),
                "total_elapsed": round(sum(r.elapsed or 0 for r in recs), 3),
                "total_tokens":  sum(r.tokens_total for r in recs),
                "total_retrievals": sum(r.retrieval_count for r in recs),
                "failed":        sum(1 for r in recs if r.status == "failed"),
                "avg_confidence": (
                    round(sum(r.confidence for r in recs if r.confidence is not None) /
                          max(1, sum(1 for r in recs if r.confidence is not None)), 3)
                    if any(r.confidence is not None for r in recs) else None
                ),
            }
        return summary

    def summary(self) -> dict[str, Any]:
        """Full summary dict for InvestigationState and dashboard."""
        return {
            "investigation_id": self._id,
            "total_records":    len(self._records),
            "total_tokens":     self.total_tokens(),
            "total_elapsed_s":  self.total_elapsed(),
            "total_retrievals": self.total_retrievals(),
            "failed_stages":    len(self.failed_stages()),
            "retry_count":      len(self.retries()),
            "per_stage":        self.per_stage_summary(),
        }

    def to_timeline(self) -> list[dict[str, Any]]:
        """
        Return stage records sorted chronologically.
        Suitable for dashboard timeline replay.
        """
        return [r.to_dict() for r in sorted(self._records, key=lambda r: r.start)]

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize for storage in InvestigationState.investigation_metrics."""
        return {
            "investigation_id": self._id,
            "records":          [r.to_dict() for r in self._records],
            "summary":          self.summary(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InvestigationMetrics":
        m = cls(investigation_id=data.get("investigation_id", ""))
        for rd in data.get("records", []):
            try:
                rec = StageMetric.from_dict(rd)
                m._records.append(rec)
            except Exception:
                pass
        return m

    def __repr__(self) -> str:
        return (
            f"InvestigationMetrics(id={self._id!r}, "
            f"records={len(self._records)}, "
            f"tokens={self.total_tokens()}, "
            f"elapsed={self.total_elapsed()}s)"
        )


# =============================================================================
# STATE INTEGRATION HELPERS
# =============================================================================

def metrics_from_state(state: dict[str, Any]) -> InvestigationMetrics:
    """Load or create InvestigationMetrics from state dict."""
    raw = state.get("investigation_metrics")
    if raw and isinstance(raw, dict) and raw.get("records"):
        return InvestigationMetrics.from_dict(raw)
    return InvestigationMetrics(
        investigation_id=state.get("investigation_id", "")
    )


def update_state_metrics(
    state:   dict[str, Any],
    metrics: InvestigationMetrics,
) -> dict[str, Any]:
    """Return a partial state update dict with serialized metrics."""
    return {"investigation_metrics": metrics.to_dict()}


# =============================================================================
# REVIEW STRATEGY HELPER (Phase 17)
# =============================================================================

def determine_review_focus(metrics: InvestigationMetrics, state: dict[str, Any]) -> list[str]:
    """
    Phase 17: determine which sections Global_Reviewer should focus on.
    Returns a list of focus areas instead of reviewing everything.

    Decision rules:
      - evidence_score < 0.5   → focus on evidence
      - technical_analysis failed or skipped → focus on technical
      - root_cause retried      → focus on root_cause
      - everything fine         → focus on report quality only
    """
    focus: list[str] = []

    evidence_score = float(state.get("evidence_score") or 0.0)
    if evidence_score < 0.5:
        focus.append("evidence")

    tech_recs = metrics.by_capability("technical_analysis")
    if tech_recs and any(r.status in ("failed", "skipped") for r in tech_recs):
        focus.append("technical")

    if metrics.retries():
        # Find which capability was retried
        retry_caps = {r.capability for r in metrics.retries() if r.capability}
        focus.extend(sorted(retry_caps))

    if not focus:
        focus.append("report_quality")

    return focus
