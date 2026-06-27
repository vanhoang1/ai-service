"""
evaluation_store.py — SQLite-backed persistence for Investigation Evaluation Framework.

Tables:
  evaluations      — one row per investigation evaluation
  agent_scores     — per-agent scores (linked to evaluation_id)
  human_feedback   — user feedback linked to investigation_id
  case_library     — high-quality investigations as reusable cases
  regression_log   — detected regression events

Public API:
  save_evaluation(report)          — persist EvaluationReport
  save_feedback(inv_id, type, comment) — save human feedback
  get_evaluation(inv_id)           — retrieve evaluation by investigation_id
  get_dashboard_stats()            — aggregate metrics for dashboard
  get_recent_scores(n)             — last N overall scores (for regression)
  detect_regressions(dim, value)   — compare value to rolling baseline
  get_case_library(limit, category) — browse cases
  get_agent_leaderboard()          — per-agent average scores
  get_active_alerts(since_hours)   — alerts from recent evaluations
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Generator

logger = logging.getLogger("evaluation_store")

# _DB_PATH is intentionally a function, not a module-level constant.
# The old pattern  Path(os.getenv("EVALUATION_DB_PATH", "evaluation.db"))
# used a bare relative path that resolved to CWD at import time — wrong when
# the process is launched from a directory other than the ai-service root.
_PROJECT_ROOT = Path(__file__).parent


def _db_path() -> Path:
    """Return the resolved evaluation DB path — evaluated fresh on every call."""
    raw = os.getenv("EVALUATION_DB_PATH", "").strip()
    return Path(raw if raw else str(_PROJECT_ROOT / "evaluation.db")).resolve()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id      TEXT PRIMARY KEY,
    investigation_id   TEXT NOT NULL,
    timestamp          TEXT NOT NULL,
    email_category     TEXT,
    scope_status       TEXT,
    outcome            TEXT,
    overall_score      REAL,
    quality_grade      TEXT,
    business_score     REAL,
    technical_score    REAL,
    evidence_score     REAL,
    root_cause_score   REAL,
    human_score        REAL,
    retrieval_score    REAL,
    runtime_score      REAL,
    retry_count        INTEGER DEFAULT 0,
    questions_asked    INTEGER DEFAULT 0,
    hallucination_count INTEGER DEFAULT 0,
    total_latency_ms   REAL DEFAULT 0,
    verified_rcs       INTEGER DEFAULT 0,
    review_score       INTEGER DEFAULT 0,
    alert_count        INTEGER DEFAULT 0,
    alerts             TEXT,
    agent_scorecard    TEXT,
    dimension_details  TEXT,
    case_eligible      INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS human_feedback (
    feedback_id        TEXT PRIMARY KEY,
    investigation_id   TEXT NOT NULL,
    feedback_type      TEXT NOT NULL,
    comment            TEXT,
    timestamp          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_library (
    case_id            TEXT PRIMARY KEY,
    investigation_id   TEXT NOT NULL,
    email_category     TEXT,
    problem_summary    TEXT,
    root_causes        TEXT,
    fix_suggestions    TEXT,
    quality_score      REAL,
    outcome            TEXT,
    evidence_count     INTEGER DEFAULT 0,
    timestamp          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS regression_log (
    id                 TEXT PRIMARY KEY,
    detected_at        TEXT NOT NULL,
    dimension          TEXT NOT NULL,
    current_value      REAL,
    baseline_value     REAL,
    delta              REAL,
    alert_level        TEXT
);

CREATE INDEX IF NOT EXISTS idx_eval_inv      ON evaluations(investigation_id);
CREATE INDEX IF NOT EXISTS idx_eval_time     ON evaluations(timestamp);
CREATE INDEX IF NOT EXISTS idx_eval_category ON evaluations(email_category);
CREATE INDEX IF NOT EXISTS idx_fb_inv        ON human_feedback(investigation_id);
CREATE INDEX IF NOT EXISTS idx_case_category ON case_library(email_category);
"""


# =============================================================================
# CONNECTION HELPERS
# =============================================================================

@contextmanager
def _conn() -> Generator[sqlite3.Connection, None, None]:
    """Context manager: open, yield, commit/rollback, close."""
    con = sqlite3.connect(str(_db_path()), timeout=10, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    """Create tables if they don't exist. Safe to call multiple times."""
    p = _db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as con:
        con.executescript(_SCHEMA)
    logger.info("EvaluationStore initialised at %s", p)


# =============================================================================
# WRITE OPERATIONS
# =============================================================================

def save_evaluation(report: dict[str, Any]) -> str:
    """
    Persist an EvaluationReport (from evaluation_framework.evaluate_investigation).
    Returns evaluation_id.
    """
    dim = report.get("dimension_scores", {})
    _ensure_init()

    with _conn() as con:
        con.execute(
            """
            INSERT OR REPLACE INTO evaluations (
                evaluation_id, investigation_id, timestamp, email_category, scope_status,
                outcome, overall_score, quality_grade,
                business_score, technical_score, evidence_score,
                root_cause_score, human_score, retrieval_score, runtime_score,
                retry_count, questions_asked, hallucination_count, total_latency_ms,
                verified_rcs, review_score, alert_count,
                alerts, agent_scorecard, dimension_details, case_eligible
            ) VALUES (
                :evaluation_id, :investigation_id, :timestamp, :email_category, :scope_status,
                :outcome, :overall_score, :quality_grade,
                :business_score, :technical_score, :evidence_score,
                :root_cause_score, :human_score, :retrieval_score, :runtime_score,
                :retry_count, :questions_asked, :hallucination_count, :total_latency_ms,
                :verified_rcs, :review_score, :alert_count,
                :alerts, :agent_scorecard, :dimension_details, :case_eligible
            )
            """,
            {
                "evaluation_id":      report.get("evaluation_id", f"EVAL-{uuid.uuid4().hex[:8].upper()}"),
                "investigation_id":   report.get("investigation_id", ""),
                "timestamp":          report.get("timestamp", datetime.now(timezone.utc).isoformat()),
                "email_category":     report.get("email_category", ""),
                "scope_status":       report.get("scope_status", ""),
                "outcome":            report.get("outcome", ""),
                "overall_score":      report.get("overall_score", 0.0),
                "quality_grade":      report.get("quality_grade", "F"),
                "business_score":     dim.get("business", 0.0),
                "technical_score":    dim.get("technical", 0.0),
                "evidence_score":     dim.get("evidence", 0.0),
                "root_cause_score":   dim.get("root_cause", 0.0),
                "human_score":        dim.get("human_interaction", 0.0),
                "retrieval_score":    dim.get("retrieval", 0.0),
                "runtime_score":      dim.get("runtime", 0.0),
                "retry_count":        report.get("retry_count", 0),
                "questions_asked":    report.get("questions_asked", 0),
                "hallucination_count": report.get("hallucination_count", 0),
                "total_latency_ms":   report.get("total_latency_ms", 0.0),
                "verified_rcs":       report.get("verified_rcs", 0),
                "review_score":       report.get("review_score", 0),
                "alert_count":        report.get("alert_count", 0),
                "alerts":             json.dumps(report.get("alerts", []), ensure_ascii=False),
                "agent_scorecard":    json.dumps(report.get("agent_scorecard", {}), ensure_ascii=False),
                "dimension_details":  json.dumps(report.get("dimension_details", {}), ensure_ascii=False),
                "case_eligible":      1 if report.get("case_library_eligible") else 0,
            },
        )

    # Save to case library if eligible
    if report.get("case_library_eligible") and report.get("case_entry"):
        save_case_library_entry(report["case_entry"])

    # Detect regressions for overall score
    _check_and_log_regression("overall", report.get("overall_score", 0.0))

    return report.get("evaluation_id", "")


def save_feedback(
    investigation_id: str,
    feedback_type:    str,   # "correct" | "incorrect" | "helpful" | "not_helpful"
    comment:          str = "",
) -> str:
    """Save human feedback linked to an investigation."""
    _ensure_init()
    fid = f"FB-{uuid.uuid4().hex[:8].upper()}"
    with _conn() as con:
        con.execute(
            """
            INSERT INTO human_feedback (feedback_id, investigation_id, feedback_type, comment, timestamp)
            VALUES (?, ?, ?, ?, ?)
            """,
            (fid, investigation_id, feedback_type, comment, datetime.now(timezone.utc).isoformat()),
        )
    return fid


def save_case_library_entry(entry: dict[str, Any]) -> None:
    """Save a case library entry (only called for eligible investigations)."""
    _ensure_init()
    with _conn() as con:
        con.execute(
            """
            INSERT OR REPLACE INTO case_library (
                case_id, investigation_id, email_category, problem_summary,
                root_causes, fix_suggestions, quality_score, outcome, evidence_count, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.get("case_id", f"CASE-{uuid.uuid4().hex[:8]}"),
                entry.get("investigation_id", ""),
                entry.get("email_category", ""),
                entry.get("problem_summary", ""),
                json.dumps(entry.get("root_causes", []), ensure_ascii=False),
                json.dumps(entry.get("fix_suggestions", []), ensure_ascii=False),
                entry.get("quality_score", 0.0),
                entry.get("outcome", ""),
                entry.get("evidence_count", 0),
                entry.get("timestamp", datetime.now(timezone.utc).isoformat()),
            ),
        )


# =============================================================================
# REGRESSION DETECTION
# =============================================================================

_REGRESSION_WARNING_DELTA = -0.10   # 10% drop → WARNING
_REGRESSION_ALERT_DELTA   = -0.20   # 20% drop → ALERT
_ROLLING_WINDOW           = 10      # last N evaluations for baseline


def get_recent_scores(dimension: str = "overall", n: int = _ROLLING_WINDOW) -> list[float]:
    """Return last N scores for a dimension (for regression baseline)."""
    _ensure_init()
    col_map = {
        "overall":    "overall_score",
        "business":   "business_score",
        "technical":  "technical_score",
        "evidence":   "evidence_score",
        "root_cause": "root_cause_score",
        "retrieval":  "retrieval_score",
        "runtime":    "runtime_score",
    }
    col = col_map.get(dimension, "overall_score")
    with _conn() as con:
        rows = con.execute(
            f"SELECT {col} FROM evaluations ORDER BY timestamp DESC LIMIT ?", (n,)
        ).fetchall()
    return [float(r[0]) for r in rows if r[0] is not None]


def _check_and_log_regression(dimension: str, current: float) -> dict[str, Any] | None:
    """Compare current to rolling baseline; log and return regression if detected."""
    recent = get_recent_scores(dimension, _ROLLING_WINDOW)
    if len(recent) < 3:
        return None  # not enough data

    # baseline = average of all but the newest (which is `current`)
    baseline = sum(recent[1:]) / len(recent[1:])
    delta    = current - baseline

    if delta <= _REGRESSION_ALERT_DELTA:
        level = "alert"
    elif delta <= _REGRESSION_WARNING_DELTA:
        level = "warning"
    else:
        return None  # no regression

    entry = {
        "id":            f"REG-{uuid.uuid4().hex[:8].upper()}",
        "detected_at":   datetime.now(timezone.utc).isoformat(),
        "dimension":     dimension,
        "current_value": round(current, 3),
        "baseline_value": round(baseline, 3),
        "delta":         round(delta, 3),
        "alert_level":   level,
    }
    with _conn() as con:
        con.execute(
            "INSERT INTO regression_log (id, detected_at, dimension, current_value, "
            "baseline_value, delta, alert_level) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                entry["id"], entry["detected_at"], entry["dimension"],
                entry["current_value"], entry["baseline_value"],
                entry["delta"], entry["alert_level"],
            ),
        )
    logger.warning(
        "Regression detected — %s: current=%.3f baseline=%.3f delta=%.3f [%s]",
        dimension, current, baseline, delta, level,
    )
    return entry


# =============================================================================
# READ OPERATIONS
# =============================================================================

def get_evaluation(investigation_id: str) -> dict[str, Any] | None:
    """Retrieve evaluation by investigation_id (most recent if multiple)."""
    _ensure_init()
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM evaluations WHERE investigation_id = ? ORDER BY timestamp DESC LIMIT 1",
            (investigation_id,),
        ).fetchone()
    if not row:
        return None
    return _row_to_eval(row)


def get_dashboard_stats(days: int = 30) -> dict[str, Any]:
    """
    Aggregate metrics for the quality dashboard.
    Returns stats for the last `days` days.
    """
    _ensure_init()
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

    with _conn() as con:
        total = con.execute(
            "SELECT COUNT(*) FROM evaluations WHERE timestamp >= ?", (since,)
        ).fetchone()[0]

        if total == 0:
            return {"total": 0, "period_days": days}

        agg = con.execute(
            """
            SELECT
                AVG(overall_score),
                AVG(business_score), AVG(technical_score), AVG(evidence_score),
                AVG(root_cause_score), AVG(human_score), AVG(retrieval_score),
                AVG(runtime_score),
                AVG(retry_count), AVG(questions_asked), AVG(hallucination_count),
                AVG(total_latency_ms),
                SUM(CASE WHEN outcome = 'APPROVED' THEN 1 ELSE 0 END),
                SUM(CASE WHEN outcome = 'NEEDS_HUMAN' THEN 1 ELSE 0 END),
                SUM(CASE WHEN quality_grade = 'A' THEN 1 ELSE 0 END),
                SUM(CASE WHEN quality_grade = 'B' THEN 1 ELSE 0 END),
                SUM(CASE WHEN quality_grade = 'C' THEN 1 ELSE 0 END),
                SUM(CASE WHEN quality_grade IN ('D','F') THEN 1 ELSE 0 END),
                SUM(CASE WHEN alert_count > 0 THEN 1 ELSE 0 END),
                SUM(case_eligible)
            FROM evaluations WHERE timestamp >= ?
            """,
            (since,),
        ).fetchone()

        category_counts = con.execute(
            "SELECT email_category, COUNT(*) FROM evaluations WHERE timestamp >= ? GROUP BY email_category",
            (since,),
        ).fetchall()

        top_alerts = con.execute(
            """
            SELECT json_each.value as alert
            FROM evaluations, json_each(alerts)
            WHERE timestamp >= ? AND alerts != '[]'
            """,
            (since,),
        ).fetchall()

        recent_10 = con.execute(
            """
            SELECT overall_score, timestamp, email_category, quality_grade
            FROM evaluations WHERE timestamp >= ?
            ORDER BY timestamp DESC LIMIT 10
            """,
            (since,),
        ).fetchall()

    (
        avg_overall, avg_biz, avg_tech, avg_ev, avg_rc, avg_human, avg_ret, avg_run,
        avg_retry, avg_questions, avg_hall, avg_latency,
        approved, needs_human,
        grade_a, grade_b, grade_c, grade_df,
        with_alerts, case_eligible,
    ) = agg

    alert_texts: dict[str, int] = {}
    for row in top_alerts:
        try:
            obj = json.loads(row[0])
            if isinstance(obj, dict):
                key = obj.get("id", "")
                alert_texts[key] = alert_texts.get(key, 0) + 1
        except Exception:
            pass

    return {
        "period_days":      days,
        "total":            total,
        "average_score":    round(avg_overall or 0, 3),
        "dimension_averages": {
            "business":          round(avg_biz   or 0, 3),
            "technical":         round(avg_tech  or 0, 3),
            "evidence":          round(avg_ev    or 0, 3),
            "root_cause":        round(avg_rc    or 0, 3),
            "human_interaction": round(avg_human or 0, 3),
            "retrieval":         round(avg_ret   or 0, 3),
            "runtime":           round(avg_run   or 0, 3),
        },
        "averages": {
            "retry_count":      round(avg_retry    or 0, 2),
            "questions_asked":  round(avg_questions or 0, 2),
            "hallucinations":   round(avg_hall     or 0, 2),
            "latency_ms":       round(avg_latency  or 0, 1),
        },
        "outcomes": {
            "approved":     int(approved or 0),
            "needs_human":  int(needs_human or 0),
        },
        "grade_distribution": {
            "A": int(grade_a  or 0),
            "B": int(grade_b  or 0),
            "C": int(grade_c  or 0),
            "D_or_F": int(grade_df or 0),
        },
        "investigations_with_alerts": int(with_alerts or 0),
        "case_library_entries":       int(case_eligible or 0),
        "category_distribution":      {r[0]: r[1] for r in category_counts},
        "top_alert_types":            dict(sorted(alert_texts.items(), key=lambda x: -x[1])[:5]),
        "recent_10": [
            {
                "score":    round(float(r[0] or 0), 3),
                "timestamp": r[1],
                "category":  r[2],
                "grade":     r[3],
            }
            for r in recent_10
        ],
    }


def get_case_library(
    limit:    int = 20,
    offset:   int = 0,
    category: str | None = None,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """Browse Case Library entries."""
    _ensure_init()
    query = "SELECT * FROM case_library WHERE quality_score >= ?"
    params: list[Any] = [min_score]
    if category:
        query += " AND email_category = ?"
        params.append(category)
    query += " ORDER BY quality_score DESC, timestamp DESC LIMIT ? OFFSET ?"
    params += [limit, offset]

    with _conn() as con:
        rows = con.execute(query, params).fetchall()

    return [
        {
            "case_id":          row["case_id"],
            "investigation_id": row["investigation_id"],
            "email_category":   row["email_category"],
            "problem_summary":  row["problem_summary"],
            "root_causes":      _parse_json_col(row["root_causes"]),
            "fix_suggestions":  _parse_json_col(row["fix_suggestions"]),
            "quality_score":    round(float(row["quality_score"] or 0), 3),
            "outcome":          row["outcome"],
            "evidence_count":   row["evidence_count"],
            "timestamp":        row["timestamp"],
        }
        for row in rows
    ]


def get_regression_history(limit: int = 20) -> list[dict[str, Any]]:
    """Return recent regression events, newest first."""
    _ensure_init()
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM regression_log ORDER BY detected_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_active_alerts(since_hours: int = 24) -> list[dict[str, Any]]:
    """Return all alert entries from evaluations in the last N hours."""
    _ensure_init()
    since = (datetime.now(timezone.utc) - timedelta(hours=since_hours)).isoformat()
    with _conn() as con:
        rows = con.execute(
            """
            SELECT evaluation_id, investigation_id, timestamp, email_category, overall_score, alerts
            FROM evaluations
            WHERE timestamp >= ? AND alerts != '[]' AND alert_count > 0
            ORDER BY timestamp DESC
            """,
            (since,),
        ).fetchall()

    result = []
    for row in rows:
        try:
            alerts = json.loads(row["alerts"] or "[]")
        except Exception:
            alerts = []
        result.append({
            "evaluation_id":    row["evaluation_id"],
            "investigation_id": row["investigation_id"],
            "timestamp":        row["timestamp"],
            "email_category":   row["email_category"],
            "overall_score":    round(float(row["overall_score"] or 0), 3),
            "alerts":           alerts,
        })
    return result


def get_agent_leaderboard() -> list[dict[str, Any]]:
    """
    Compute per-agent average scores across all evaluations.
    Returns list sorted by avg_accuracy descending.
    """
    _ensure_init()
    with _conn() as con:
        rows = con.execute(
            "SELECT agent_scorecard FROM evaluations ORDER BY timestamp DESC LIMIT 100"
        ).fetchall()

    aggregates: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        try:
            sc = json.loads(row[0] or "{}")
        except Exception:
            continue
        for agent, metrics in sc.items():
            if agent not in aggregates:
                aggregates[agent] = {k: [] for k in metrics}
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    aggregates[agent][k].append(float(v))

    return sorted(
        [
            {
                "agent":          agent,
                "avg_accuracy":   round(sum(m.get("accuracy", [0])) / max(len(m.get("accuracy", [1])), 1), 3),
                "avg_confidence": round(sum(m.get("avg_confidence", [0])) / max(len(m.get("avg_confidence", [1])), 1), 3),
                "avg_latency_ms": round(sum(m.get("latency_ms", [0])) / max(len(m.get("latency_ms", [1])), 1), 1),
                "total_retries":  int(sum(m.get("retry_count", [0]))),
                "sample_count":   len(m.get("accuracy", [])),
            }
            for agent, m in aggregates.items()
        ],
        key=lambda x: -x["avg_accuracy"],
    )


def get_feedback_for_investigation(investigation_id: str) -> list[dict[str, Any]]:
    """Get human feedback for a specific investigation."""
    _ensure_init()
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM human_feedback WHERE investigation_id = ? ORDER BY timestamp",
            (investigation_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# =============================================================================
# HELPERS
# =============================================================================

_initialised = False


def _ensure_init() -> None:
    global _initialised
    if not _initialised:
        init_db()
        _initialised = True


def _parse_json_col(value: str | None) -> Any:
    if not value:
        return []
    try:
        return json.loads(value)
    except Exception:
        return []


def _row_to_eval(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for col in ("alerts", "agent_scorecard", "dimension_details"):
        d[col] = _parse_json_col(d.get(col))
    return d
