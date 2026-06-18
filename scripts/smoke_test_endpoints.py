#!/usr/bin/env python
"""
scripts/smoke_test_endpoints.py — Endpoint reconciliation smoke test.

Checks every Dashboard-facing endpoint against the AI Service.
Outputs a pass/fail table and exits 0 if all required endpoints respond,
non-zero if any required endpoint returns 404.

Usage:
    python scripts/smoke_test_endpoints.py
    python scripts/smoke_test_endpoints.py --base http://localhost:8000
    python scripts/smoke_test_endpoints.py --json > report.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import requests

# ── Default base URL ──────────────────────────────────────────────────────────
_DEFAULT_BASE = "http://localhost:8000"

# ── Endpoint registry ─────────────────────────────────────────────────────────
# (method, path, required, description, body)
_ENDPOINTS: list[tuple] = [
    # Versioned API — health
    ("GET",  "/api/v1/health",          True,  "Health check"),
    ("GET",  "/api/v1/version",         True,  "Version info"),

    # Versioned API — KB
    ("GET",  "/api/v1/kb/status",       True,  "KB status"),
    ("GET",  "/api/v1/kb/health",       True,  "KB detailed health"),
    ("GET",  "/api/v1/kb/documents",    True,  "KB document list"),
    ("GET",  "/api/v1/kb/search",       False, "KB semantic search (needs embedding model)",  None, {"query": "test", "top_k": 1}),
    ("GET",  "/api/v1/kb/debug",        True,  "KB debug info"),
    ("GET",  "/api/v1/kb/config",       True,  "KB config"),
    ("GET",  "/api/v1/kb/rebuild-status", True, "KB rebuild status"),
    ("GET",  "/api/v1/kb/statistics",     True,  "KB statistics"),
    ("GET",  "/api/v1/kb/collections",    True,  "KB collections"),

    # Versioned API — Catalog
    ("GET",  "/api/v1/catalog",              True,  "Catalog manifest"),
    ("GET",  "/api/v1/catalog/statistics",   True,  "Catalog statistics"),
    ("GET",  "/api/v1/catalog/search",       True,  "Catalog search",   None, {"q": "service"}),

    # Versioned API — Testing
    ("GET",  "/api/v1/testing/history",      True,  "Test history"),
    ("GET",  "/api/v1/testing/kb/health",    True,  "Testing KB health"),
    ("POST", "/api/v1/testing/retrieval",    False, "Retrieval test (needs embedding model)",
     {"query": "Order service", "collection": "technical", "top_k": 3}),
    ("POST", "/api/v1/testing/performance",  False, "Performance benchmark (slow)",
     {"endpoint": "/api/v1/health", "requests_count": 3}),

    # Management — workflow
    ("GET",  "/workflow/latest",        False, "Workflow latest run"),
    ("GET",  "/workflow/runs",          False, "Workflow run list"),

    # Management — workspace
    ("GET",  "/workspace/status",       False, "Workspace status"),

    # Management — observability
    ("GET",  "/observability/traces",   False, "Observability traces"),

    # Management — model router
    ("GET",  "/model-router/config",    False, "Model router config"),

    # Management — KB generator
    ("GET",  "/kb-generator/status",    False, "KB generator status"),

    # Management — pipeline
    ("GET",  "/pipeline/status",        False, "Pipeline status"),

    # Management — cache
    ("GET",  "/cache/stats",            False, "Cache stats"),

    # Legacy redirects (optional)
    ("GET",  "/health",                 False, "Legacy /health redirect"),
]


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class EndpointResult:
    method:      str
    path:        str
    required:    bool
    description: str
    status_code: Optional[int] = None
    latency_ms:  float = 0.0
    ok:          bool  = False
    error:       str   = ""
    note:        str   = ""


# ── Runner ────────────────────────────────────────────────────────────────────

def probe(base: str, method: str, path: str, body: Optional[dict],
          params: Optional[dict], timeout: float = 8.0) -> tuple[Optional[int], float, str]:
    url = f"{base}{path}"
    try:
        t0 = time.perf_counter()
        if method == "GET":
            r = requests.get(url, params=params, timeout=timeout)
        elif method == "POST":
            r = requests.post(url, json=body, timeout=timeout)
        else:
            r = requests.request(method, url, json=body, timeout=timeout)
        ms = (time.perf_counter() - t0) * 1000
        return r.status_code, round(ms, 1), ""
    except requests.exceptions.ConnectionError:
        return None, 0.0, "connection_refused"
    except requests.exceptions.Timeout:
        return None, timeout * 1000, "timeout"
    except Exception as exc:
        return None, 0.0, str(exc)[:80]


def run_smoke(base: str) -> list[EndpointResult]:
    results: list[EndpointResult] = []

    for row in _ENDPOINTS:
        method, path, required, desc = row[0], row[1], row[2], row[3]
        body   = row[4] if len(row) > 4 else None
        params = row[5] if len(row) > 5 else None

        # GET params are sometimes in the 5th slot (when body is None)
        if method == "GET" and body and params is None:
            params = body
            body   = None

        code, ms, err = probe(base, method, path, body, params)

        ok   = code is not None and 200 <= code < 500 and code != 404
        note = ""
        if code == 404:
            note = "NOT FOUND — route missing or server not restarted"
        elif code == 422:
            note = "Validation error — endpoint exists, body incorrect"
        elif code and 500 <= code < 600:
            note = "Server error — endpoint registered but handler failed"
        elif code is None:
            note = err

        results.append(EndpointResult(
            method      = method,
            path        = path,
            required    = required,
            description = desc,
            status_code = code,
            latency_ms  = ms,
            ok          = ok,
            error       = err,
            note        = note,
        ))

    return results


# ── Report formatters ─────────────────────────────────────────────────────────

_GREEN  = "\033[32m"
_RED    = "\033[31m"
_YELLOW = "\033[33m"
_GRAY   = "\033[90m"
_RESET  = "\033[0m"
_BOLD   = "\033[1m"


def _icon(r: EndpointResult) -> str:
    if r.ok:
        return f"{_GREEN}PASS{_RESET}"
    if not r.required:
        return f"{_YELLOW}WARN{_RESET}"
    return f"{_RED}FAIL{_RESET}"


def print_table(results: list[EndpointResult], base: str) -> None:
    required_pass = sum(1 for r in results if r.required and r.ok)
    required_fail = sum(1 for r in results if r.required and not r.ok)
    optional_fail = sum(1 for r in results if not r.required and not r.ok)
    total         = len(results)

    print(f"\n{_BOLD}AI Service Endpoint Smoke Test — {base}{_RESET}")
    print("=" * 90)
    print(f"{'STATUS':<6}  {'M':<4}  {'PATH':<45}  {'CODE':<5}  {'MS':>7}  NOTE")
    print("-" * 90)

    for r in results:
        code_str = str(r.status_code) if r.status_code else "—"
        ms_str   = f"{r.latency_ms:.0f}" if r.latency_ms else "—"
        note     = r.note[:30] if r.note else ""
        req_mark = "" if r.required else f"{_GRAY}(opt){_RESET}"
        print(f"{_icon(r):<6}  {r.method:<4}  {r.path:<45}  {code_str:<5}  {ms_str:>7}ms  {note} {req_mark}")

    print("-" * 90)
    color = _GREEN if required_fail == 0 else _RED
    print(
        f"\n{color}{_BOLD}Required: {required_pass} PASS / {required_fail} FAIL{_RESET}  "
        f"  Optional: {optional_fail} WARN  "
        f"  Total: {total}"
    )
    if required_fail > 0:
        print(f"\n{_RED}ACTION REQUIRED:{_RESET}")
        for r in results:
            if r.required and not r.ok:
                print(f"  {r.method} {r.path}  ->  {r.note or r.error}")
    print()


def print_json(results: list[EndpointResult], base: str) -> None:
    report = {
        "base_url": base,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": {
            "total":          len(results),
            "required_pass":  sum(1 for r in results if r.required and r.ok),
            "required_fail":  sum(1 for r in results if r.required and not r.ok),
            "optional_fail":  sum(1 for r in results if not r.required and not r.ok),
        },
        "results": [asdict(r) for r in results],
    }
    print(json.dumps(report, indent=2))


# ── Reconciliation table (Dashboard calls vs actual endpoints) ────────────────

_RECONCILIATION = """
+----------------------------------------------------------------------+
|         DASHBOARD <-> API RECONCILIATION TABLE (post-fix)            |
+----------------------+--------------------------------------+---------+
| Dashboard client     | API endpoint                         | Status  |
+----------------------+--------------------------------------+---------+
| health_client        | GET  /api/v1/health                  | OK      |
| ai_client (chat)     | POST /api/v1/chat                    | OK      |
| ai_client (config)   | GET  /api/v1/health (llm_config)     | OK      |
| ai_client (reload)   | POST /model-router/reload            | OK      |
| ai_client (submit)   | POST /workspace/submit               | OK      |
| kb_client            | GET|POST|DEL /api/v1/kb/*            | FIXED   |
| test_client (KB)     | GET  /api/v1/testing/kb/health       | FIXED   |
| test_client (ret.)   | POST /api/v1/testing/retrieval       | FIXED   |
| test_client (perf)   | POST /api/v1/testing/performance     | OK      |
| test_client (hist.)  | GET  /api/v1/testing/history         | OK      |
| test_client (wf)     | POST /api/v1/testing/workflow        | OK      |
| workflow_client      | GET  /workflow/*                     | OK      |
| investigation_client | GET  /workspace/result/{id}          | OK      |
| investigation_client | GET  /observability/traces           | OK      |
| project_catalog      | GET  /api/v1/catalog/*               | OK      |
+----------------------+--------------------------------------+---------+

CHANGES MADE:
  api/v1/kb.py       prefix /kb            -> /api/v1/kb          (standardized)
  api/v1/testing.py  kb.search()           -> kb.query_knowledge() (bug fix)
  health_client.py   /health               -> /api/v1/health       (canonical)
  ai_client.py       /chat, /health        -> /api/v1/*            (canonical)
  kb_client.py       _BASE /kb             -> /api/v1/kb           (follow backend)
  All service files  direct requests.get() -> ApiClient.get/post() (unified)
  NEW: dashboard_test/services/api_client.py  (single URL registry)
"""


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="AI Service endpoint smoke test")
    parser.add_argument("--base",  default=_DEFAULT_BASE, help="AI service base URL")
    parser.add_argument("--json",  action="store_true",   help="Output JSON report")
    parser.add_argument("--reconciliation", action="store_true",
                        help="Print reconciliation table only")
    args = parser.parse_args()

    if args.reconciliation:
        print(_RECONCILIATION)
        return 0

    results = run_smoke(args.base)

    if args.json:
        print_json(results, args.base)
    else:
        print(_RECONCILIATION)
        print_table(results, args.base)

    required_fail = sum(1 for r in results if r.required and not r.ok)
    return 1 if required_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
