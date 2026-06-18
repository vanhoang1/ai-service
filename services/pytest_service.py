"""
services/pytest_service.py — Pytest runner and test history for AI Testing Center.
"""
from __future__ import annotations

import json
import queue
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).parent.parent   # D:\Source\ai-service
_TESTS_DIR    = _PROJECT_ROOT / "tests"

try:
    from dashboard_test.config import TEST_REPORTS, TEST_LOGS
except ImportError:
    TEST_REPORTS = Path(r"D:\Test\reports")
    TEST_LOGS    = Path(r"D:\Test\logs")

JUNIT_XML     = TEST_REPORTS / "junit.xml"
COVERAGE_JSON = TEST_REPORTS / "coverage.json"
HISTORY_DB    = TEST_REPORTS / "test_history.db"

KNOWN_MARKERS: list[str] = [
    "unit", "integration", "workflow", "kb",
    "retrieval", "performance", "regression", "slow",
]

CATEGORY_MARKERS: dict[str, str] = {
    "Unit Tests":         "unit",
    "Integration Tests":  "integration",
    "Workflow Tests":     "workflow",
    "KB Tests":           "kb",
    "Retrieval Tests":    "retrieval",
    "Performance":        "performance",
    "Regression":         "regression",
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class TestConfig:
    markers:    list[str] = field(default_factory=list)
    files:      list[str] = field(default_factory=list)   # absolute paths or relative to _TESTS_DIR
    verbose:    bool      = True
    fail_fast:  bool      = False
    coverage:   bool      = False
    extra_args: list[str] = field(default_factory=list)


@dataclass
class FailureInfo:
    name:      str
    classname: str  = ""
    message:   str  = ""
    traceback: str  = ""
    stdout:    str  = ""
    duration:  float = 0.0


@dataclass
class TestRun:
    run_id:       str
    started:      float
    total:        int   = 0
    passed:       int   = 0
    failed:       int   = 0
    skipped:      int   = 0
    errors:       int   = 0
    duration:     float = 0.0
    exit_code:    int   = -1
    output:       str   = ""
    failures:     list[FailureInfo] = field(default_factory=list)
    coverage_pct: Optional[float]   = None
    status:       str   = "running"   # running|passed|failed|error|stopped
    markers:      list[str] = field(default_factory=list)
    files:        list[str] = field(default_factory=list)

    @property
    def health_pct(self) -> float:
        if self.total == 0:
            return 100.0
        return round(self.passed / self.total * 100, 1)

    def duration_fmt(self) -> str:
        m, s = divmod(int(self.duration), 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"


# =============================================================================
# HISTORY DATABASE
# =============================================================================

class TestHistoryDB:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._path = str(db_path)
        self._lock = threading.Lock()
        self._init()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self._path, check_same_thread=False)
        c.row_factory = sqlite3.Row
        return c

    def _init(self) -> None:
        with self._lock, self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id    TEXT PRIMARY KEY,
                    started   REAL,
                    duration  REAL,
                    total     INTEGER,
                    passed    INTEGER,
                    failed    INTEGER,
                    skipped   INTEGER,
                    errors    INTEGER,
                    exit_code INTEGER,
                    status    TEXT,
                    markers   TEXT,
                    files     TEXT,
                    output    TEXT,
                    failures  TEXT,
                    coverage  REAL
                )
            """)

    def save(self, run: TestRun) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run.run_id, run.started, run.duration,
                    run.total, run.passed, run.failed, run.skipped, run.errors,
                    run.exit_code, run.status,
                    json.dumps(run.markers),
                    json.dumps(run.files),
                    run.output[-80000:],
                    json.dumps([asdict(f) for f in run.failures]),
                    run.coverage_pct,
                ),
            )

    def list_runs(self, limit: int = 50) -> list[dict]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT * FROM runs ORDER BY started DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> Optional[dict]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    def last_run(self) -> Optional[dict]:
        runs = self.list_runs(limit=1)
        return runs[0] if runs else None

    def last_failed_nodeids(self) -> list[str]:
        for r in self.list_runs(limit=20):
            if r.get("failed", 0) > 0:
                try:
                    failures = json.loads(r.get("failures") or "[]")
                    return [f["name"] for f in failures if f.get("name")]
                except Exception:
                    pass
        return []

    def delete_run(self, run_id: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM runs WHERE run_id=?", (run_id,))


_db: Optional[TestHistoryDB] = None
_db_lock = threading.Lock()


def get_history_db() -> TestHistoryDB:
    global _db
    if _db is None:
        with _db_lock:
            if _db is None:
                _db = TestHistoryDB(HISTORY_DB)
    return _db


# =============================================================================
# TEST DISCOVERY
# =============================================================================

def discover_test_files(root: Path = _TESTS_DIR) -> dict[str, list[Path]]:
    """
    Recursively find all test_*.py and *_test.py files.
    Returns {folder_rel: [Path, ...]} ordered dict.
    """
    tree: dict[str, list[Path]] = {}
    if not root.exists():
        return tree

    seen: set[Path] = set()
    candidates: list[Path] = []
    for pattern in ("test_*.py", "*_test.py"):
        for p in sorted(root.rglob(pattern)):
            if p not in seen:
                seen.add(p)
                candidates.append(p)

    for path in sorted(candidates):
        rel = path.parent.relative_to(root)
        folder = str(rel) if str(rel) != "." else "(root)"
        tree.setdefault(folder, []).append(path)
    return tree


# =============================================================================
# JUNIT XML PARSING
# =============================================================================

def parse_junit(xml_path: Path = JUNIT_XML) -> tuple[dict, list[FailureInfo]]:
    empty = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "time": 0.0}
    if not xml_path.exists():
        return empty, []
    try:
        root  = ET.parse(xml_path).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        if suite is None:
            return empty, []
        total   = int(suite.attrib.get("tests",    0))
        failed  = int(suite.attrib.get("failures", 0))
        errors  = int(suite.attrib.get("errors",   0))
        skipped = int(suite.attrib.get("skipped",  0))
        elapsed = float(suite.attrib.get("time",   0.0))
        stats   = {
            "total":   total,
            "passed":  max(0, total - failed - errors - skipped),
            "failed":  failed, "errors": errors,
            "skipped": skipped, "time":  round(elapsed, 2),
        }
        failures: list[FailureInfo] = []
        for tc in suite.findall(".//testcase"):
            fail_el = tc.find("failure")
            err_el  = tc.find("error")
            el = fail_el or err_el
            if el is None:
                continue
            name      = tc.attrib.get("name",      "")
            classname = tc.attrib.get("classname",  "")
            duration  = float(tc.attrib.get("time", 0.0))
            message   = el.attrib.get("message", "")
            traceback = el.text or ""
            sout_el   = tc.find("system-out") or tc.find("captured-out")
            failures.append(FailureInfo(
                name      = f"{classname}::{name}" if classname else name,
                classname = classname,
                message   = message,
                traceback = traceback[:3000],
                stdout    = (sout_el.text or "")[:500] if sout_el else "",
                duration  = duration,
            ))
        return stats, failures
    except Exception:
        return empty, []


# =============================================================================
# COMMAND BUILDER
# =============================================================================

def build_pytest_cmd(config: TestConfig) -> list[str]:
    TEST_REPORTS.mkdir(parents=True, exist_ok=True)
    TEST_LOGS.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-m", "pytest"]
    if config.verbose:
        cmd.append("-v")
    if config.fail_fast:
        cmd.append("-x")
    if config.coverage:
        cmd += ["--cov=.", "--cov-report=term-missing",
                f"--cov-report=json:{COVERAGE_JSON}"]

    cmd += [
        "--tb=short",
        f"--junitxml={JUNIT_XML}",
        "-p", "no:warnings",
        "--color=no",      # disable ANSI so output is clean
    ]
    if config.markers:
        cmd += ["-m", " or ".join(config.markers)]
    cmd.extend(config.extra_args)

    if config.files:
        for f in config.files:
            p = Path(f)
            cmd.append(str(p) if p.is_absolute() else str(_TESTS_DIR / f))
    else:
        cmd.append(str(_TESTS_DIR))

    return cmd


# =============================================================================
# ASYNC RUNNER  (background thread + queue — works on Windows)
# =============================================================================

def start_pytest_async(config: TestConfig) -> tuple[str, "subprocess.Popen", queue.Queue]:
    """
    Starts pytest in a background thread.
    Returns (run_id, proc, output_queue).
    Lines are put into the queue. None sentinel signals end.
    """
    run_id = uuid.uuid4().hex[:12]
    cmd    = build_pytest_cmd(config)

    proc = subprocess.Popen(
        cmd, cwd=str(_PROJECT_ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )

    out_q: queue.Queue = queue.Queue()

    def _reader():
        for line in proc.stdout:
            out_q.put(line.rstrip())
        proc.wait()
        out_q.put(None)   # sentinel

    threading.Thread(target=_reader, daemon=True, name=f"pytest-{run_id}").start()
    return run_id, proc, out_q


def finalise_run(
    run_id:  str,
    started: float,
    config:  TestConfig,
    output_lines: list[str],
    proc: "subprocess.Popen",
) -> TestRun:
    """Called once the queue sentinel is received. Builds and persists the TestRun."""
    run = TestRun(
        run_id    = run_id,
        started   = started,
        duration  = round(time.time() - started, 2),
        exit_code = proc.returncode or 0,
        output    = "\n".join(output_lines),
        markers   = config.markers,
        files     = config.files,
    )
    run.status = "passed" if run.exit_code == 0 else (
        "error" if run.exit_code == 2 else "failed"
    )

    stats, failures = parse_junit()
    run.total    = stats["total"]
    run.passed   = stats["passed"]
    run.failed   = stats["failed"] + stats["errors"]
    run.skipped  = stats["skipped"]
    run.failures = failures

    if config.coverage and COVERAGE_JSON.exists():
        try:
            cov = json.loads(COVERAGE_JSON.read_text())
            run.coverage_pct = round(
                cov.get("totals", {}).get("percent_covered", 0), 1
            )
        except Exception:
            pass

    get_history_db().save(run)
    return run
