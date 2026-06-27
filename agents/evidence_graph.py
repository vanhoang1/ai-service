"""
agents/evidence_graph.py — Evidence Graph (Phase 14).

Design contract:
  - Evidence_Collector builds an EvidenceGraph instead of returning a flat list.
  - Root_Cause_Analyzer reads the graph structure, NOT text.
  - Relationships encode the semantic connection between pieces of evidence.
  - Graph is stored as evidence_graph in InvestigationState (JSON dict).

Node types:
  finding     — analyst finding (business, technical, support)
  observation — raw observed fact from KB or email
  fact        — coordinator-verified fact
  hypothesis  — proposed explanation (from Root_Cause_Analyzer)
  root_cause  — coordinator-verified root cause

Edge relationship types:
  supports         — this evidence supports the target hypothesis/finding
  contradicts      — this evidence contradicts the target
  derived_from     — this node was derived/inferred from the target
  implies          — this node implies the target (weaker than supports)
  conflicts        — hard conflict (same claim, different values)
  corroborates     — independent confirmation of same claim
"""

from __future__ import annotations

import json as _json
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

# Valid node types
NODE_TYPES = frozenset({
    "finding", "observation", "fact", "hypothesis", "root_cause",
})

# Valid relationship types
EDGE_TYPES = frozenset({
    "supports", "contradicts", "derived_from", "implies",
    "conflicts", "corroborates",
})

# Relationship polarities: +1 = positive signal, -1 = negative signal
EDGE_POLARITY: dict[str, float] = {
    "supports":     +1.0,
    "corroborates": +0.8,
    "implies":      +0.5,
    "derived_from": +0.3,
    "conflicts":    -0.8,
    "contradicts":  -1.0,
}


# =============================================================================
# GRAPH NODE
# =============================================================================

@dataclass
class EvidenceNode:
    """A node in the evidence graph."""

    id:         str
    type:       str        # from NODE_TYPES
    content:    str        # human-readable description
    source:     str        # "Business_Analyst" | "Evidence_Collector" | "Technical_Analyst" …
    confidence: float      # 0.0–1.0
    metadata:   dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type not in NODE_TYPES:
            raise ValueError(f"Invalid node type '{self.type}'. Valid: {sorted(NODE_TYPES)}")
        self.confidence = max(0.0, min(1.0, self.confidence))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id":         self.id,
            "type":       self.type,
            "content":    self.content,
            "source":     self.source,
            "confidence": self.confidence,
            "metadata":   self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvidenceNode":
        return cls(
            id=d["id"],
            type=d["type"],
            content=d["content"],
            source=d.get("source", ""),
            confidence=float(d.get("confidence", 0.5)),
            metadata=dict(d.get("metadata", {})),
        )

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, EvidenceNode) and self.id == other.id


# =============================================================================
# GRAPH EDGE
# =============================================================================

@dataclass
class EvidenceEdge:
    """A directed edge: source → relationship → target."""

    source_id:    str
    target_id:    str
    relationship: str    # from EDGE_TYPES
    weight:       float  # 0.0–1.0, strength of relationship
    explanation:  str    # human-readable reason

    def __post_init__(self) -> None:
        if self.relationship not in EDGE_TYPES:
            raise ValueError(
                f"Invalid edge type '{self.relationship}'. Valid: {sorted(EDGE_TYPES)}"
            )
        self.weight = max(0.0, min(1.0, self.weight))

    @property
    def polarity(self) -> float:
        """Return signed weight: positive = supporting signal, negative = contradicting."""
        return EDGE_POLARITY.get(self.relationship, 0.0) * self.weight

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id":    self.source_id,
            "target_id":    self.target_id,
            "relationship": self.relationship,
            "weight":       self.weight,
            "explanation":  self.explanation,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvidenceEdge":
        return cls(
            source_id=d["source_id"],
            target_id=d["target_id"],
            relationship=d["relationship"],
            weight=float(d.get("weight", 0.5)),
            explanation=d.get("explanation", ""),
        )


# =============================================================================
# EVIDENCE GRAPH
# =============================================================================

class EvidenceGraph:
    """
    Directed graph connecting pieces of investigation evidence.

    Usage (Evidence_Collector):
        g = EvidenceGraph()
        n1 = g.add_node("finding", "OrderService crashes on null barcode", "Technical_Analyst", 0.9)
        n2 = g.add_node("observation", "Stack trace in logs at 14:32", "Evidence_Collector", 0.95)
        g.add_edge(n2.id, n1.id, "supports", weight=0.9, explanation="Log confirms the crash")

    Usage (Root_Cause_Analyzer):
        hypotheses = g.get_by_type("hypothesis")
        supported = g.net_support_score(hyp.id)
        contradicted = g.get_contradicting(hyp.id)
    """

    def __init__(self) -> None:
        self._nodes: dict[str, EvidenceNode] = {}
        self._edges: list[EvidenceEdge]      = []

    # ── Write ─────────────────────────────────────────────────────────────────

    def add_node(
        self,
        node_type:  str,
        content:    str,
        source:     str,
        confidence: float = 0.5,
        metadata:   Optional[dict] = None,
        node_id:    Optional[str]  = None,
    ) -> EvidenceNode:
        """Add a node and return it."""
        nid  = node_id or f"{node_type[:3].upper()}-{str(uuid.uuid4())[:6]}"
        node = EvidenceNode(
            id=nid,
            type=node_type,
            content=content,
            source=source,
            confidence=confidence,
            metadata=metadata or {},
        )
        self._nodes[nid] = node
        return node

    def add_edge(
        self,
        source_id:    str,
        target_id:    str,
        relationship: str,
        weight:       float = 0.5,
        explanation:  str   = "",
    ) -> EvidenceEdge:
        """Add a directed edge source → relationship → target."""
        if source_id not in self._nodes:
            raise KeyError(f"Source node '{source_id}' not in graph")
        if target_id not in self._nodes:
            raise KeyError(f"Target node '{target_id}' not in graph")
        edge = EvidenceEdge(
            source_id=source_id,
            target_id=target_id,
            relationship=relationship,
            weight=weight,
            explanation=explanation,
        )
        self._edges.append(edge)
        return edge

    def add_node_with_edges(
        self,
        node_type:   str,
        content:     str,
        source:      str,
        confidence:  float,
        edges:       list[tuple[str, str, float, str]],
        metadata:    Optional[dict] = None,
    ) -> EvidenceNode:
        """
        Convenience: add node + multiple edges at once.
        edges: [(target_id, relationship, weight, explanation), ...]
        """
        node = self.add_node(node_type, content, source, confidence, metadata)
        for target_id, rel, weight, explanation in edges:
            if target_id in self._nodes:
                self.add_edge(node.id, target_id, rel, weight, explanation)
        return node

    # ── Read ──────────────────────────────────────────────────────────────────

    def get_node(self, node_id: str) -> Optional[EvidenceNode]:
        return self._nodes.get(node_id)

    def get_by_type(self, node_type: str) -> list[EvidenceNode]:
        return [n for n in self._nodes.values() if n.type == node_type]

    def get_by_source(self, source: str) -> list[EvidenceNode]:
        return [n for n in self._nodes.values() if n.source == source]

    def get_edges(self, relationship: Optional[str] = None) -> list[EvidenceEdge]:
        if relationship:
            return [e for e in self._edges if e.relationship == relationship]
        return list(self._edges)

    def get_outgoing(self, node_id: str, relationship: Optional[str] = None) -> list[EvidenceEdge]:
        return [
            e for e in self._edges
            if e.source_id == node_id
            and (relationship is None or e.relationship == relationship)
        ]

    def get_incoming(self, node_id: str, relationship: Optional[str] = None) -> list[EvidenceEdge]:
        return [
            e for e in self._edges
            if e.target_id == node_id
            and (relationship is None or e.relationship == relationship)
        ]

    def get_supporting(self, node_id: str) -> list[EvidenceNode]:
        """Return nodes that support (→) node_id."""
        edges = self.get_incoming(node_id, "supports")
        edges += self.get_incoming(node_id, "corroborates")
        edges += self.get_incoming(node_id, "implies")
        return [self._nodes[e.source_id] for e in edges if e.source_id in self._nodes]

    def get_contradicting(self, node_id: str) -> list[EvidenceNode]:
        """Return nodes that contradict (→) node_id."""
        edges = self.get_incoming(node_id, "contradicts")
        edges += self.get_incoming(node_id, "conflicts")
        return [self._nodes[e.source_id] for e in edges if e.source_id in self._nodes]

    def get_derived_from(self, node_id: str) -> list[EvidenceNode]:
        """Return nodes that node_id was derived from."""
        edges = self.get_outgoing(node_id, "derived_from")
        return [self._nodes[e.target_id] for e in edges if e.target_id in self._nodes]

    # ── Analysis ──────────────────────────────────────────────────────────────

    def net_support_score(self, node_id: str) -> float:
        """
        Calculate net support score for a node.
        Sum of polarity-weighted edges pointing at this node.
        Positive = well-supported, negative = contradicted.
        """
        score = 0.0
        for edge in self.get_incoming(node_id):
            score += edge.polarity
        return round(score, 4)

    def strongest_hypotheses(self, top_k: int = 3) -> list[tuple[EvidenceNode, float]]:
        """
        Return (hypothesis_node, net_support_score) pairs sorted by score descending.
        Used by Root_Cause_Analyzer to prioritize candidates.
        """
        pairs = [
            (node, self.net_support_score(node.id))
            for node in self.get_by_type("hypothesis")
        ]
        return sorted(pairs, key=lambda x: x[1], reverse=True)[:top_k]

    def contradicted_hypotheses(self) -> list[tuple[EvidenceNode, list[EvidenceNode]]]:
        """Return (hypothesis, [contradicting_nodes]) for hypotheses with net_score < 0."""
        result = []
        for node in self.get_by_type("hypothesis"):
            contra = self.get_contradicting(node.id)
            if contra and self.net_support_score(node.id) < 0:
                result.append((node, contra))
        return result

    def verified_root_causes(self, min_support: float = 0.5) -> list[EvidenceNode]:
        """Return root_cause nodes with net support above threshold."""
        return [
            n for n in self.get_by_type("root_cause")
            if self.net_support_score(n.id) >= min_support
        ]

    def orphan_nodes(self) -> list[EvidenceNode]:
        """Return nodes with no edges (isolated observations — may need investigation)."""
        connected = {e.source_id for e in self._edges} | {e.target_id for e in self._edges}
        return [n for n in self._nodes.values() if n.id not in connected]

    def evidence_coverage(self) -> dict[str, Any]:
        """Summary statistics for coordinator validation."""
        type_counts = {t: 0 for t in NODE_TYPES}
        for n in self._nodes.values():
            type_counts[n.type] = type_counts.get(n.type, 0) + 1

        rel_counts = {r: 0 for r in EDGE_TYPES}
        for e in self._edges:
            rel_counts[e.relationship] = rel_counts.get(e.relationship, 0) + 1

        hyp_scores = self.strongest_hypotheses()

        return {
            "node_count":         len(self._nodes),
            "edge_count":         len(self._edges),
            "type_distribution":  type_counts,
            "relationship_counts": rel_counts,
            "top_hypotheses":     [
                {"id": n.id, "content": n.content[:120], "score": s}
                for n, s in hyp_scores
            ],
            "contradicted_count": len(self.contradicted_hypotheses()),
            "orphan_count":       len(self.orphan_nodes()),
        }

    # ── LLM Context ───────────────────────────────────────────────────────────

    def to_summary_text(self, max_nodes: int = 20, max_chars: int = 4000) -> str:
        """
        Render graph as structured text for LLM consumption (Root_Cause_Analyzer input).
        Includes node list + adjacency relationships.
        """
        lines = ["=== Evidence Graph Summary ==="]

        # Nodes by type
        for ntype in ("fact", "observation", "finding", "hypothesis", "root_cause"):
            nodes = self.get_by_type(ntype)
            if not nodes:
                continue
            lines.append(f"\n{ntype.upper()}S ({len(nodes)}):")
            for n in nodes[:max_nodes // len(NODE_TYPES) + 2]:
                score_txt = f" [net_support={self.net_support_score(n.id):+.2f}]" if ntype in ("hypothesis", "root_cause") else ""
                lines.append(f"  [{n.id}] (conf={n.confidence:.2f}){score_txt}: {n.content[:200]}")

        # Key relationships
        lines.append("\nRELATIONSHIPS (sample):")
        for edge in self._edges[:30]:
            src = self._nodes.get(edge.source_id)
            tgt = self._nodes.get(edge.target_id)
            if src and tgt:
                lines.append(
                    f"  {src.id}({src.type}) --[{edge.relationship} w={edge.weight:.2f}]--> "
                    f"{tgt.id}({tgt.type}): {edge.explanation[:100]}"
                )

        text = "\n".join(lines)
        return text[:max_chars]

    # ── Merge ─────────────────────────────────────────────────────────────────

    def merge(self, other: "EvidenceGraph") -> None:
        """Merge another graph into this one (union of nodes + edges)."""
        for nid, node in other._nodes.items():
            if nid not in self._nodes:
                self._nodes[nid] = node
        for edge in other._edges:
            if (edge.source_id in self._nodes and edge.target_id in self._nodes
                    and not self._has_edge(edge.source_id, edge.target_id, edge.relationship)):
                self._edges.append(edge)

    def _has_edge(self, src: str, tgt: str, rel: str) -> bool:
        return any(
            e.source_id == src and e.target_id == tgt and e.relationship == rel
            for e in self._edges
        )

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable dict for InvestigationState.evidence_graph storage."""
        return {
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "edges": [e.to_dict() for e in self._edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceGraph":
        g = cls()
        for nd in data.get("nodes", []):
            try:
                node = EvidenceNode.from_dict(nd)
                g._nodes[node.id] = node
            except Exception:
                pass
        for ed in data.get("edges", []):
            try:
                edge = EvidenceEdge.from_dict(ed)
                if edge.source_id in g._nodes and edge.target_id in g._nodes:
                    g._edges.append(edge)
            except Exception:
                pass
        return g

    def to_json(self) -> str:
        return _json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "EvidenceGraph":
        return cls.from_dict(_json.loads(text))

    # ── Node iteration ────────────────────────────────────────────────────────

    def iter_nodes(self, node_type: Optional[str] = None) -> Iterator[EvidenceNode]:
        for n in self._nodes.values():
            if node_type is None or n.type == node_type:
                yield n

    def __len__(self) -> int:
        return len(self._nodes)

    def __repr__(self) -> str:
        return f"EvidenceGraph(nodes={len(self._nodes)}, edges={len(self._edges)})"


# =============================================================================
# BUILDER HELPERS — for Evidence_Collector
# =============================================================================

def build_from_analyst_outputs(
    business_findings: list[dict],
    technical_findings: list[dict],
    support_findings:   list[dict],
    evidence_list:      list[dict],
) -> EvidenceGraph:
    """
    Build an EvidenceGraph from legacy analyst output dicts.
    Used as bridge during migration from flat lists to graph.
    """
    g = EvidenceGraph()

    # Business findings → observation nodes
    for f in business_findings:
        area    = f.get("area", "Business")
        finding = f.get("finding", "")
        sev     = f.get("severity", "medium")
        conf    = {"critical": 0.9, "high": 0.8, "medium": 0.6, "low": 0.4}.get(sev, 0.5)
        g.add_node("finding", f"[{area}] {finding}", "Business_Analyst", conf,
                   metadata={"severity": sev, "impact": f.get("impact", "")})

    # Technical findings → observation nodes
    for f in technical_findings:
        comp    = f.get("component", "")
        issue   = f.get("issue", f.get("risk", ""))
        sev     = f.get("severity", "medium")
        conf    = {"critical": 0.9, "high": 0.8, "medium": 0.6, "low": 0.4}.get(sev, 0.5)
        g.add_node("finding", f"[{comp}] {issue}", "Technical_Analyst", conf,
                   metadata={"severity": sev})

    # Support findings → observation nodes
    for f in support_findings:
        desc = f.get("description", f.get("finding", str(f)))
        g.add_node("observation", desc, "Support_Analyst", 0.7)

    # Evidence → fact nodes, link to findings where possible
    finding_nodes = g.get_by_type("finding")
    for ev in evidence_list:
        desc  = ev.get("description", str(ev))
        conf  = float(ev.get("confidence", 0.5))
        node  = g.add_node("fact", desc, "Evidence_Collector", conf,
                            metadata={"type": ev.get("type", ""),
                                      "source": ev.get("source", "")})
        # Heuristic link: if evidence content overlaps with a finding content
        for fn in finding_nodes:
            if any(word in fn.content.lower() for word in desc.lower().split()[:5] if len(word) > 4):
                g.add_edge(node.id, fn.id, "supports", weight=conf,
                           explanation="Evidence content overlaps with finding")
                break

    return g
