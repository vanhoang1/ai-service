"""
workflow_tracker.py — Thread-safe in-memory workflow run tracker.

Tracks processing phases for admin email investigations and exposes
them via REST + SSE endpoints and an HTML graph viewer.

FastAPI router: /workflow/*
  GET  /workflow/runs              → danh sách runs gần đây
  GET  /workflow/run/{run_id}      → snapshot của một run
  GET  /workflow/latest            → run mới nhất
  GET  /workflow/graph/{run_id}    → HTML graph viewer (dùng cho st.components iframe)
  GET  /workflow/events/{run_id}   → SSE stream (real-time updates)
"""

import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, StreamingResponse

logger = logging.getLogger("workflow_tracker")

# ── Node definitions — thứ tự hiển thị trong graph ───────────────────────────
WORKFLOW_NODES = [
    {"id": "intake",      "label": "Intake",              "icon": "📥"},
    {"id": "classify",    "label": "Classification",      "icon": "🏷️"},
    {"id": "investigate", "label": "Business Analyst",    "icon": "🔍"},
    {"id": "retrieve",    "label": "Retrieval",           "icon": "📚"},
    {"id": "review",      "label": "Validation",          "icon": "✅"},
    {"id": "report",      "label": "Response Generation", "icon": "📝"},
]

SUBSTEPS: Dict[str, List[str]] = {
    "investigate": [
        "Load Context",
        "Search VectorDB",
        "Build Prompt",
        "Call LLM",
        "Validate Output",
    ]
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class NodeState:
    node_id: str
    label: str
    icon: str
    status: str = "pending"         # pending | running | completed | failed
    start_time: Optional[float] = None
    end_time:   Optional[float] = None
    logs:     List[str] = field(default_factory=list)
    subtasks: List[dict] = field(default_factory=list)

    @property
    def duration_ms(self) -> Optional[int]:
        if self.start_time and self.end_time:
            return int((self.end_time - self.start_time) * 1000)
        return None

    def to_dict(self) -> dict:
        return {
            "node_id":     self.node_id,
            "label":       self.label,
            "icon":        self.icon,
            "status":      self.status,
            "start_time":  self.start_time,
            "end_time":    self.end_time,
            "duration_ms": self.duration_ms,
            "logs":        list(self.logs),
            "subtasks":    [dict(s) for s in self.subtasks],
        }


@dataclass
class WorkflowRun:
    run_id:      str
    started_at:  float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    status:      str = "running"    # running | completed | failed
    source_file: str = ""
    nodes: Dict[str, NodeState] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "run_id":      self.run_id,
            "started_at":  self.started_at,
            "finished_at": self.finished_at,
            "status":      self.status,
            "source_file": self.source_file,
            "nodes":       {k: v.to_dict() for k, v in self.nodes.items()},
        }


# =============================================================================
# TRACKER SINGLETON
# =============================================================================

class WorkflowTracker:
    """Thread-safe in-memory tracker for workflow runs."""

    MAX_RUNS = 50

    def __init__(self) -> None:
        self._lock       = threading.Lock()
        self._runs:       Dict[str, WorkflowRun] = {}
        self._recent:     List[str] = []           # newest first
        self._subscribers: Dict[str, List[queue.Queue]] = {}

    # ── Run lifecycle ─────────────────────────────────────────────────────────

    def start_run(self, source_file: str = "") -> str:
        """Create a new workflow run and return its run_id."""
        run_id = f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        nodes: Dict[str, NodeState] = {}
        for node_def in WORKFLOW_NODES:
            nid = node_def["id"]
            subtasks = [{"label": s, "status": "pending"} for s in SUBSTEPS.get(nid, [])]
            nodes[nid] = NodeState(
                node_id=nid,
                label=node_def["label"],
                icon=node_def["icon"],
                subtasks=subtasks,
            )
        run = WorkflowRun(run_id=run_id, source_file=source_file, nodes=nodes)

        with self._lock:
            self._runs[run_id]   = run
            self._recent.insert(0, run_id)
            if len(self._recent) > self.MAX_RUNS:
                old = self._recent.pop()
                self._runs.pop(old, None)
                self._subscribers.pop(old, None)

        logger.info("[WORKFLOW] start_run: %s source=%s", run_id, source_file)
        self._publish(run_id, {"type": "run_started", "run_id": run_id, "source_file": source_file})
        return run_id

    def finish_run(self, run_id: str, failed: bool = False) -> None:
        """Mark a run as completed or failed."""
        with self._lock:
            run = self._runs.get(run_id)
            if not run:
                return
            run.finished_at = time.time()
            run.status      = "failed" if failed else "completed"
            status = run.status

        self._publish(run_id, {"type": "run_done", "run_id": run_id, "status": status})
        logger.info("[WORKFLOW] finish_run: %s status=%s", run_id, status)

    # ── Node lifecycle ────────────────────────────────────────────────────────

    def node_start(self, run_id: str, node_id: str, log: str = "") -> None:
        with self._lock:
            node = self._get_node(run_id, node_id)
            if not node:
                return
            node.status     = "running"
            node.start_time = time.time()
            if log:
                node.logs.append(log)
            snapshot = node.to_dict()
        logger.info("[EVENT] node_start: run=%s node=%s", run_id, node_id)
        self._publish(run_id, {"type": "node_update", "run_id": run_id, "node": snapshot})

    def node_progress(
        self,
        run_id:  str,
        node_id: str,
        subtask: str,
        status:  str = "running",
        log:     str = "",
    ) -> None:
        with self._lock:
            node = self._get_node(run_id, node_id)
            if not node:
                return
            for st in node.subtasks:
                if st["label"] == subtask:
                    st["status"] = status
                    break
            if log:
                node.logs.append(log)
            snapshot = node.to_dict()
        self._publish(run_id, {"type": "node_update", "run_id": run_id, "node": snapshot})

    def node_done(
        self,
        run_id:  str,
        node_id: str,
        log:     str = "",
        failed:  bool = False,
    ) -> None:
        with self._lock:
            node = self._get_node(run_id, node_id)
            if not node:
                return
            node.status   = "failed" if failed else "completed"
            node.end_time = time.time()
            if log:
                node.logs.append(log)
            for st in node.subtasks:
                if st["status"] in ("pending", "running"):
                    st["status"] = "failed" if failed else "completed"
            snapshot = node.to_dict()
        logger.info("[EVENT] node_done: run=%s node=%s status=%s", run_id, node_id, snapshot["status"])
        self._publish(run_id, {"type": "node_update", "run_id": run_id, "node": snapshot})

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_run(self, run_id: str) -> Optional[dict]:
        with self._lock:
            run = self._runs.get(run_id)
            return run.to_dict() if run else None

    def get_latest(self) -> Optional[dict]:
        with self._lock:
            if not self._recent:
                return None
            return self._runs[self._recent[0]].to_dict()

    def list_runs(self, limit: int = 20) -> list:
        with self._lock:
            result = []
            for rid in self._recent[:limit]:
                run = self._runs.get(rid)
                if run:
                    result.append({
                        "run_id":      run.run_id,
                        "status":      run.status,
                        "started_at":  run.started_at,
                        "finished_at": run.finished_at,
                        "source_file": run.source_file,
                    })
            return result

    # ── SSE subscription ──────────────────────────────────────────────────────

    def subscribe(self, run_id: str):
        """Generator that yields SSE lines for a run until it finishes."""
        q: queue.Queue = queue.Queue()
        logger.info("[SSE] subscribe: run=%s", run_id)

        with self._lock:
            if run_id not in self._subscribers:
                self._subscribers[run_id] = []
            self._subscribers[run_id].append(q)
            run = self._runs.get(run_id)
            if run:
                # Send current snapshot first
                q.put_nowait(json.dumps({"type": "snapshot", "run": run.to_dict()}, ensure_ascii=False))
                if run.status != "running":
                    q.put_nowait(None)  # sentinel

        def _gen():
            while True:
                try:
                    item = q.get(timeout=30)
                    if item is None:
                        yield 'data: {"type": "done"}\n\n'
                        break
                    yield f"data: {item}\n\n"
                    try:
                        parsed = json.loads(item)
                        if parsed.get("type") == "run_done":
                            yield 'data: {"type": "done"}\n\n'
                            break
                    except Exception:
                        pass
                except queue.Empty:
                    yield 'data: {"type": "heartbeat"}\n\n'

        return _gen()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_node(self, run_id: str, node_id: str) -> Optional[NodeState]:
        """Must be called with self._lock held."""
        run = self._runs.get(run_id)
        return run.nodes.get(node_id) if run else None

    def _publish(self, run_id: str, event: dict) -> None:
        msg = json.dumps(event, ensure_ascii=False)
        with self._lock:
            queues = list(self._subscribers.get(run_id, []))
        if queues:
            logger.debug("[EVENT] publish: run=%s type=%s subscribers=%d",
                         run_id, event.get("type"), len(queues))
        for q in queues:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass


# ── Module-level singleton ────────────────────────────────────────────────────
_tracker: Optional[WorkflowTracker] = None


def get_tracker() -> WorkflowTracker:
    global _tracker
    if _tracker is None:
        _tracker = WorkflowTracker()
    return _tracker


# =============================================================================
# HTML GRAPH VIEWER
# =============================================================================

_GRAPH_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; overflow: hidden; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: #0d1117; color: #e6edf3;
  padding: 9px 12px 6px;
  display: flex; flex-direction: column;
}

/* ── Status bar ───────────────────────────────────────────────────────── */
.sb {
  display: flex; align-items: center; gap: 7px;
  padding: 5px 10px;
  background: #161b22; border: 1px solid #30363d; border-radius: 6px;
  margin-bottom: 9px; font-size: 11px; flex-shrink: 0;
}
.sb-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.s-running  .sb-dot { background: #f59e0b; animation: blink 1.2s ease-in-out infinite; }
.s-completed .sb-dot { background: #3fb950; }
.s-failed   .sb-dot { background: #f85149; }
.s-idle     .sb-dot { background: #30363d; }
.sb-status { font-weight: 600; }
.sb-id { color: #484f58; font-family: monospace; font-size: 10px; }
.sb-timer { margin-left: auto; font-family: monospace; font-size: 11px; font-weight: 700; }
.s-running   .sb-timer { color: #f59e0b; }
.s-completed .sb-timer { color: #3fb950; }
.s-failed    .sb-timer { color: #f85149; }

/* ── Workflow container — two-row layout (icons+arrows / labels) ──────────── */
.wf-container {
  display: flex; flex-direction: column; align-items: center;
  flex-shrink: 0; padding: 2px 0 0;
}
/* Icon row: icons + arrows in one fixed-height row → arrows always at icon center */
.wf-icon-row { display: flex; align-items: center; justify-content: center; }
/* Label row: below icons — height variation here NEVER shifts the arrows above */
.wf-label-row { display: flex; justify-content: center; margin-top: 5px; }

/* ── Icon cell (one per node — lives in .wf-icon-row) ─────────────────────── */
.wf-icon-cell {
  width: 68px; height: 50px;
  display: flex; align-items: center; justify-content: center;
  cursor: pointer; user-select: none; flex-shrink: 0;
}
.wf-icon-cell:hover .nc-wrap { transform: translateY(-2px); }
/* ── Label cell (one per node — lives in .wf-label-row) ───────────────────── */
.wf-label-cell {
  width: 68px;
  display: flex; flex-direction: column; align-items: center;
  cursor: pointer; user-select: none; flex-shrink: 0;
}
/* Spacer in label row — same width as .wf-arrow so labels stay under their icons */
.wf-label-spacer { flex: 0 0 28px; }
.nc-wrap {
  position: relative; width: 50px; height: 50px; flex-shrink: 0;
  transition: transform .18s ease;
}
.nc {
  width: 50px; height: 50px; border-radius: 50%;
  border: 2px solid #30363d; background: #161b22;
  display: flex; align-items: center; justify-content: center; font-size: 19px;
  transition: border-color .3s, background .3s, box-shadow .3s;
}
.wf-icon-cell.running .nc {
  border-color: #f59e0b;
  background: radial-gradient(ellipse, #1f1a06 0%, #161b22 70%);
  animation: nodePulse 2s ease-in-out infinite;
}
.wf-icon-cell.completed .nc { border-color: #3fb950; background: #0b1f10; }
.wf-icon-cell.failed   .nc  { border-color: #f85149; background: #1f0b0b; }
.wf-icon-cell.selected .nc  { outline: 2px solid #58a6ff; outline-offset: 3px; }

/* Outer glow ring */
.nc-glow {
  position: absolute; inset: -5px; border-radius: 50%;
  border: 1.5px solid transparent; pointer-events: none;
}
.wf-icon-cell.running .nc-glow {
  border-color: rgba(245,158,11,.35);
  animation: glowPulse 2s ease-in-out infinite;
}

/* SVG spinner */
.nc-spin {
  position: absolute; inset: 0; border-radius: 50%;
  opacity: 0; pointer-events: none; transition: opacity .3s;
}
.wf-icon-cell.running .nc-spin { opacity: 1; }
.nc-spin svg { position: absolute; top: -3px; left: -3px; width: 56px; height: 56px; }
.spin-arc {
  fill: none; stroke: #f59e0b; stroke-width: 1.5; stroke-linecap: round;
  stroke-dasharray: 32 115;
  transform-origin: 28px 28px;
  animation: spinArc 1.3s linear infinite;
}

/* Check badge */
.nc-check {
  position: absolute; bottom: -1px; right: -1px;
  width: 15px; height: 15px; border-radius: 50%;
  background: #3fb950; border: 2px solid #0d1117;
  display: none; align-items: center; justify-content: center;
  font-size: 7px; color: #0d1117; font-weight: 900; z-index: 2;
}
.wf-icon-cell.completed .nc-check { display: flex; }

.nl {
  font-size: 9px; font-weight: 500;
  text-align: center; color: #484f58; line-height: 1.2; max-width: 66px;
  height: 22px; overflow: hidden;
}
.wf-label-cell.running  .nl { color: #f59e0b; font-weight: 700; }
.wf-label-cell.completed .nl { color: #3fb950; }
.wf-label-cell.failed   .nl  { color: #f85149; }
.nd {
  font-size: 8px; font-family: monospace; color: #30363d;
  margin-top: 2px; height: 10px; line-height: 10px; overflow: hidden;
  white-space: nowrap;
}
.wf-label-cell.running .nd  { color: #b45309; }
.wf-label-cell.completed .nd{ color: #3fb95066; }
.nsbar { width: 36px; height: 2px; background: #21262d; border-radius: 1px; margin-top: 2px; overflow: hidden; display: none; }
.nsfill { height: 100%; background: #f59e0b; border-radius: 1px; transition: width .5s ease; }
.wf-label-cell.completed .nsfill { background: #3fb950; }

/* ── Arrow — fixed width; .wf-icon-row align-items:center does the centering ── */
.wf-arrow {
  flex: 0 0 28px;
  display: flex;
  align-items: center;
  justify-content: center;
}

/* ── Edge (the horizontal line + arrowhead) ─────────────────────────────── */
.wf-edge {
  width: 24px; height: 2px;
  background: #21262d; position: relative; overflow: visible;
  transition: background .35s ease;
}
.wf-edge::after {
  content: ''; position: absolute; right: -5px; top: -4px;
  border-left: 6px solid #21262d; border-top: 5px solid transparent;
  border-bottom: 5px solid transparent; transition: border-left-color .35s ease;
}
.wf-edge.done { background: #3fb950; }
.wf-edge.done::after { border-left-color: #3fb950; }
.wf-edge.active { background: #f59e0b; }
.wf-edge.active::after { border-left-color: #f59e0b; }
.edge-dot {
  position: absolute; top: -3px; left: 0;
  width: 8px; height: 8px; border-radius: 50%;
  background: #fcd34d; box-shadow: 0 0 6px #f59e0b; opacity: 0;
}
.wf-edge.active .edge-dot { animation: edgeDot .85s ease-in-out infinite; }

/* ── Detail panel ──────────────────────────────────────────────────────── */
.dp {
  margin-top: 8px; flex: 1; min-height: 0;
  background: #161b22; border: 1px solid #30363d; border-radius: 6px;
  padding: 8px 12px; overflow-y: auto;
  scrollbar-width: thin; scrollbar-color: #30363d transparent;
}
.dp::-webkit-scrollbar { width: 4px; }
.dp::-webkit-scrollbar-thumb { background: #30363d; border-radius: 2px; }
.dp-hdr {
  display: flex; align-items: center; gap: 5px; flex-wrap: wrap;
  font-size: 11px; font-weight: 600; margin-bottom: 5px;
}
.dp-icon { font-size: 13px; }
.dp-badge {
  padding: 1px 6px; border-radius: 10px;
  font-size: 9px; font-weight: 700; text-transform: uppercase; letter-spacing: .4px;
}
.b-pending   { background: #21262d; color: #6e7681; }
.b-running   { background: #1c1a0e; color: #f59e0b; border: 1px solid rgba(245,158,11,.3); }
.b-completed { background: #0b1f10; color: #3fb950; border: 1px solid rgba(63,185,80,.3); }
.b-failed    { background: #1f0b0b; color: #f85149; border: 1px solid rgba(248,81,73,.3); }
.dp-time { margin-left: auto; font-size: 9px; color: #484f58; font-family: monospace; }
.dp-dur  { font-size: 9px; color: #484f58; font-family: monospace; }
.st-list { margin-bottom: 4px; }
.st-item { display: flex; align-items: center; gap: 4px; padding: 1px 0; font-size: 10px; color: #484f58; }
.st-item.running   { color: #f59e0b; }
.st-item.completed { color: #3fb950; }
.st-item.failed    { color: #f85149; }
.st-ic { font-size: 8px; flex-shrink: 0; width: 10px; text-align: center; }
.log-line {
  font-size: 9.5px; color: #484f58; font-family: monospace;
  padding: .5px 0; word-break: break-word; line-height: 1.4;
}
.log-line::before { content: '›'; margin-right: 4px; color: #30363d; }
.dp-empty { text-align: center; color: #484f58; padding: 14px 0; font-size: 11px; }

/* ── Animations ────────────────────────────────────────────────────────── */
@keyframes blink {
  0%,100%{opacity:1} 50%{opacity:.25}
}
@keyframes nodePulse {
  0%,100%{ box-shadow: 0 0 5px rgba(245,158,11,.3); }
  50%    { box-shadow: 0 0 18px rgba(245,158,11,.8), 0 0 6px rgba(245,158,11,.4) inset; }
}
@keyframes glowPulse {
  0%,100%{ transform: scale(1);    opacity: .8; }
  50%    { transform: scale(1.2);  opacity: .15; }
}
@keyframes spinArc {
  from{ transform: rotate(0deg); }
  to  { transform: rotate(360deg); }
}
@keyframes edgeDot {
  0%  { left: -4px; opacity: 0; }
  12% { opacity: 1; }
  88% { opacity: 1; }
  100%{ left: 24px; opacity: 0; }
}
</style>
</head>
<body>

<div id="sb" class="sb s-idle">
  <div class="sb-dot"></div>
  <span id="sb-status" class="sb-status">Chờ workflow…</span>
  <span id="sb-id" class="sb-id"></span>
  <span id="sb-timer" class="sb-timer" style="visibility:hidden">0s</span>
</div>

<div id="wf-container" class="wf-container"></div>

<div id="dp" class="dp"><div class="dp-empty">⏳ Đang khởi tạo…</div></div>

<script>
const RUN_ID     = "{{RUN_ID}}";
const API_BASE   = window.location.origin;
const NODE_ORDER = ['intake','classify','investigate','retrieve','review','report'];
const NODE_META  = {
  intake:      {label:'Intake',              icon:'📥'},
  classify:    {label:'Classification',      icon:'🏷️'},
  investigate: {label:'Business Analyst',    icon:'🔍'},
  retrieve:    {label:'Retrieval',           icon:'📚'},
  review:      {label:'Validation',          icon:'✅'},
  report:      {label:'Response Generation', icon:'📝'},
};

let gState  = null;
let selNode = null;
let poll    = null;
let tick    = null;
let runTs   = null;

/* ── 1. Build skeleton immediately — no white screen ─────────────────────── */
(function buildSkeleton() {
  const container = document.getElementById('wf-container');
  const iconRow   = document.createElement('div');
  iconRow.id = 'wf-icon-row'; iconRow.className = 'wf-icon-row';
  const labelRow  = document.createElement('div');
  labelRow.id = 'wf-label-row'; labelRow.className = 'wf-label-row';
  container.appendChild(iconRow);
  container.appendChild(labelRow);

  NODE_ORDER.forEach(function(id, i) {
    const m = NODE_META[id];

    /* icon cell — goes into iconRow */
    const ic = document.createElement('div');
    ic.id = 'n-' + id; ic.className = 'wf-icon-cell pending';
    ic.onclick = function() { toggleSel(id); };
    ic.innerHTML =
      '<div class="nc-wrap">' +
        '<div class="nc-glow"></div>' +
        '<div class="nc">' + m.icon + '</div>' +
        '<div class="nc-spin"><svg viewBox="0 0 56 56">' +
          '<circle class="spin-arc" cx="28" cy="28" r="23"/>' +
        '</svg></div>' +
        '<div class="nc-check">✓</div>' +
      '</div>';
    iconRow.appendChild(ic);

    /* label cell — goes into labelRow */
    const lc = document.createElement('div');
    lc.id = 'lbl-' + id; lc.className = 'wf-label-cell pending';
    lc.onclick = function() { toggleSel(id); };
    lc.innerHTML =
      '<div class="nl">' + m.label + '</div>' +
      '<div id="nd-' + id + '" class="nd"></div>' +
      '<div class="nsbar" id="nsbar-' + id + '">' +
        '<div class="nsfill" id="nsfill-' + id + '" style="width:0%"></div>' +
      '</div>';
    labelRow.appendChild(lc);

    if (i < NODE_ORDER.length - 1) {
      /* arrow in iconRow */
      const aw = document.createElement('div');
      aw.className = 'wf-arrow';
      const e = document.createElement('div');
      e.id = 'e-' + id; e.className = 'wf-edge';
      e.innerHTML = '<div class="edge-dot"></div>';
      aw.appendChild(e); iconRow.appendChild(aw);
      /* spacer in labelRow — same width as .wf-arrow so labels align under icons */
      const sp = document.createElement('div');
      sp.className = 'wf-label-spacer';
      labelRow.appendChild(sp);
    }
  });
})();

/* ── Helpers ─────────────────────────────────────────────────────────────── */
function fmtMs(ms) {
  if (ms == null || ms === '') return '';
  return ms < 1000 ? ms + 'ms' : (ms / 1000).toFixed(1) + 's';
}
function fmtTime(ts) {
  if (!ts) return '';
  return new Date(ts * 1000).toLocaleTimeString('vi-VN',
    {hour:'2-digit', minute:'2-digit', second:'2-digit'});
}
function fmtElapsed(startTs) {
  const s = Math.max(0, Math.floor(Date.now() / 1000 - startTs));
  return s < 60 ? s + 's' : Math.floor(s / 60) + 'm ' + (s % 60) + 's';
}
function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

/* ── 2. Targeted node update — no full rerender ──────────────────────────── */
function updateNodeEl(id, nd) {
  const el    = document.getElementById('n-'   + id);
  const lblEl = document.getElementById('lbl-' + id);
  const durEl = document.getElementById('nd-'  + id);
  const sbar  = document.getElementById('nsbar-'  + id);
  const sfill = document.getElementById('nsfill-' + id);
  if (!el) return;
  const status = nd ? nd.status : 'pending';
  const sel    = selNode === id ? ' selected' : '';
  el.className    = 'wf-icon-cell '  + status + sel;
  if (lblEl) lblEl.className = 'wf-label-cell ' + status + sel;
  if (nd) {
    durEl.textContent = nd.duration_ms != null ? fmtMs(nd.duration_ms)
                      : nd.status === 'running' ? '…' : '';
    if (nd.subtasks && nd.subtasks.length) {
      const done = nd.subtasks.filter(function(s){ return s.status === 'completed'; }).length;
      sbar.style.display = 'block';
      sfill.style.width = Math.round(done / nd.subtasks.length * 100) + '%';
    }
  } else {
    durEl.textContent = '';
  }
}

/* ── 3. Edge update ───────────────────────────────────────────────────────── */
function updateEdgeEl(fromId, fromStatus) {
  const e = document.getElementById('e-' + fromId);
  if (!e) return;
  e.className = 'wf-edge' +
    (fromStatus === 'completed' ? ' done' :
     fromStatus === 'running'   ? ' active' : '');
}

/* ── 4. Apply state snapshot (targeted DOM updates) ─────────────────────── */
function applyState(data) {
  gState = data;
  const sb = document.getElementById('sb');
  sb.className = 'sb s-' + data.status;
  document.getElementById('sb-status').textContent =
    data.status === 'running'   ? 'Đang xử lý…' :
    data.status === 'completed' ? 'Hoàn thành ✓' :
    data.status === 'failed'    ? 'Thất bại ✗'   : 'Chờ…';
  document.getElementById('sb-id').textContent =
    data.run_id ? '· ' + data.run_id.slice(-14) : '';

  const timerEl = document.getElementById('sb-timer');
  if (data.status === 'running') {
    runTs = data.started_at;
    timerEl.style.visibility = '';
    if (!tick) tick = setInterval(function() {
      if (runTs) timerEl.textContent = fmtElapsed(runTs);
    }, 1000);
  } else {
    clearInterval(tick); tick = null;
    if (data.finished_at && data.started_at) {
      timerEl.textContent = ((data.finished_at - data.started_at)).toFixed(1) + 's';
      timerEl.style.visibility = '';
    } else {
      timerEl.style.visibility = 'hidden';
    }
  }

  NODE_ORDER.forEach(function(id, i) {
    const nd = data.nodes && data.nodes[id];
    updateNodeEl(id, nd || null);
    if (i < NODE_ORDER.length - 1)
      updateEdgeEl(id, nd ? nd.status : 'pending');
  });

  refreshDetail();
}

/* ── 5. Detail panel ─────────────────────────────────────────────────────── */
function refreshDetail() {
  const dp = document.getElementById('dp');
  if (!gState) return;
  let nd = null;
  if (selNode && gState.nodes) nd = gState.nodes[selNode] || null;
  if (!nd && gState.nodes) {
    nd = Object.values(gState.nodes).find(function(n){ return n.status === 'running'; }) || null;
    if (!nd) {
      const dones = NODE_ORDER
        .map(function(id){ return gState.nodes[id]; })
        .filter(function(n){ return n && n.status === 'completed'; });
      nd = dones[dones.length - 1] || null;
    }
  }
  if (!nd) { dp.innerHTML = '<div class="dp-empty">Click vào node để xem chi tiết</div>'; return; }

  const timeStr = nd.start_time
    ? fmtTime(nd.start_time) + (nd.end_time ? ' → ' + fmtTime(nd.end_time) : ' → …')
    : '';
  let h = '<div class="dp-hdr">' +
    '<span class="dp-icon">' + nd.icon + '</span>' +
    '<span>' + esc(nd.label) + '</span>' +
    '<span class="dp-badge b-' + nd.status + '">' + nd.status + '</span>' +
    (nd.duration_ms != null ? '<span class="dp-dur">' + fmtMs(nd.duration_ms) + '</span>' : '') +
    (timeStr ? '<span class="dp-time">' + esc(timeStr) + '</span>' : '') +
    '</div>';

  if (nd.subtasks && nd.subtasks.length) {
    h += '<div class="st-list">';
    nd.subtasks.forEach(function(s) {
      const ic = s.status==='completed'?'✓':s.status==='running'?'◉':s.status==='failed'?'✗':'○';
      h += '<div class="st-item ' + s.status + '"><span class="st-ic">' + ic + '</span>' + esc(s.label) + '</div>';
    });
    h += '</div>';
  }
  if (nd.logs && nd.logs.length) {
    nd.logs.slice(-6).forEach(function(l) {
      h += '<div class="log-line">' + esc(l) + '</div>';
    });
  } else if (!nd.subtasks || !nd.subtasks.length) {
    h += '<div class="dp-empty" style="padding:5px 0">Không có log</div>';
  }
  dp.innerHTML = h;
}

function toggleSel(id) {
  selNode = (selNode === id) ? null : id;
  NODE_ORDER.forEach(function(nid) {
    const el    = document.getElementById('n-'   + nid);
    const lblEl = document.getElementById('lbl-' + nid);
    const sel   = nid === selNode;
    if (el)    el.classList.toggle('selected', sel);
    if (lblEl) lblEl.classList.toggle('selected', sel);
  });
  refreshDetail();
}

/* ── 6. Polling ──────────────────────────────────────────────────────────── */
async function fetchState() {
  if (!RUN_ID || RUN_ID === 'none') return;
  try {
    const r = await fetch(API_BASE + '/workflow/run/' + RUN_ID, {cache:'no-store'});
    if (!r.ok) {
      document.getElementById('sb-status').textContent = 'Run không tìm thấy';
      clearInterval(poll); poll = null; return;
    }
    applyState(await r.json());
    if (gState && gState.status !== 'running') { clearInterval(poll); poll = null; }
  } catch(e) {
    document.getElementById('sb-status').textContent = 'Đang kết nối…';
  }
}

/* ── 7. Boot ─────────────────────────────────────────────────────────────── */
if (RUN_ID && RUN_ID !== 'none') {
  document.getElementById('dp').innerHTML =
    '<div class="dp-empty">⏳ Đang tải trạng thái…</div>';
  fetchState();
  poll = setInterval(fetchState, 2000);
} else {
  document.getElementById('sb-status').textContent = 'Gửi email để bắt đầu';
  document.getElementById('dp').innerHTML =
    '<div class="dp-empty">Gửi email để bắt đầu theo dõi workflow</div>';
}
</script>
</body>
</html>"""


# =============================================================================
# FASTAPI ROUTER — /workflow/*
# =============================================================================

workflow_router = APIRouter(prefix="/workflow", tags=["workflow"])


@workflow_router.get("/runs")
def list_runs(limit: int = 20):
    return {"runs": get_tracker().list_runs(limit)}


@workflow_router.get("/latest")
def get_latest():
    data = get_tracker().get_latest()
    if not data:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="No runs yet")
    return data


@workflow_router.get("/run/{run_id}")
def get_run(run_id: str):
    data = get_tracker().get_run(run_id)
    if not data:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Run not found")
    return data


@workflow_router.get("/graph/{run_id}", response_class=HTMLResponse)
def graph_page(run_id: str):
    html = _GRAPH_HTML.replace("{{RUN_ID}}", run_id)
    return HTMLResponse(content=html, media_type="text/html")


@workflow_router.get("/graph", response_class=HTMLResponse)
def graph_page_none():
    html = _GRAPH_HTML.replace("{{RUN_ID}}", "none")
    return HTMLResponse(content=html, media_type="text/html")


@workflow_router.get("/events/{run_id}")
def stream_events(run_id: str):
    gen = get_tracker().subscribe(run_id)
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache, no-transform",
            "Connection":        "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
