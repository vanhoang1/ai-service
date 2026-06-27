"""
kb_smoke_tests.py — Post-rebuild retrieval smoke tests (Phase 9).

Called automatically after every successful KB rebuild (kb_generator / kb_builder).
Also callable manually: POST /api/v1/kb/smoke-test

Architecture contract:
  - Tests are driven entirely by SMOKE_TESTS list below.
  - Each test specifies a query, expected collection to have results,
    and an optional collection expected to have NO results.
  - Results are returned as JSON and stored in the last_smoke_test singleton.
  - If any test fails → warning in rebuild output (never blocks rebuild).

Usage:
    from kb_smoke_tests import run_smoke_tests, get_last_results

    results = run_smoke_tests()
    # returns SmokeTestReport dict
"""
from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger("kb_smoke_tests")


# =============================================================================
# TEST DEFINITIONS  (Phase 9)
# =============================================================================

SMOKE_TESTS: list[dict[str, Any]] = [
    {
        "id":              "ST-01",
        "description":     "Orchestrator topology should be in Prompt, NOT Business",
        "query":           "orchestrator investigation coordinator dispatch",
        "expected_in":     "prompt_collection",
        "must_not_be_in":  "business_collection",
        "min_score":       0.3,
    },
    {
        "id":              "ST-02",
        "description":     "POS system business knowledge should be in Business",
        "query":           "POS hệ thống bán hàng",
        "expected_in":     "business_collection",
        "must_not_be_in":  "prompt_collection",
        "min_score":       0.2,
    },
    {
        "id":              "ST-03",
        "description":     "Business rules should be in Business, not Prompt",
        "query":           "Business Rule quy trình nghiệp vụ",
        "expected_in":     "business_collection",
        "must_not_be_in":  "prompt_collection",
        "min_score":       0.2,
    },
    {
        "id":              "ST-04",
        "description":     "System prompt templates should be in Prompt",
        "query":           "system prompt agent template workflow",
        "expected_in":     "prompt_collection",
        "must_not_be_in":  "business_collection",
        "min_score":       0.25,
    },
    {
        "id":              "ST-05",
        "description":     "LangGraph node definitions should be in Prompt",
        "query":           "add_node StateGraph langgraph",
        "expected_in":     "prompt_collection",
        "must_not_be_in":  "business_collection",
        "min_score":       0.3,
    },
    {
        "id":              "ST-06",
        "description":     "Architecture diagrams should be in Technical",
        "query":           "architecture diagram system design modules",
        "expected_in":     "technical_collection",
        "must_not_be_in":  "prompt_collection",
        "min_score":       0.2,
    },
    {
        "id":              "ST-07",
        "description":     "Source code services should be in Source Code",
        "query":           "def service class controller router endpoint",
        "expected_in":     "source_code_collection",
        "must_not_be_in":  "prompt_collection",
        "min_score":       0.2,
    },
    {
        "id":              "ST-08",
        "description":     "Investigation workflow flow doc in Prompt, not Business",
        "query":           "investigation workflow planning dispatch validate",
        "expected_in":     "prompt_collection",
        "must_not_be_in":  "business_collection",
        "min_score":       0.25,
    },
]


# =============================================================================
# RUNNER
# =============================================================================

_last_results: dict[str, Any] | None = None


def run_smoke_tests(caller: str = "kb_smoke_tests") -> dict[str, Any]:
    """
    Run all smoke tests against the live KB.
    Returns a SmokeTestReport dict:
      {
        "total": int, "passed": int, "failed": int, "warnings": int,
        "elapsed_ms": float,
        "results": [SmokeTestResult, ...]
      }
    """
    global _last_results
    from agents.kb_retrieval_policy import search_collection

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    passed = 0
    failed = 0
    warnings = 0

    for test in SMOKE_TESTS:
        tid         = test["id"]
        query       = test["query"]
        expected    = test["expected_in"]
        must_not_be = test.get("must_not_be_in", "")
        min_score   = test.get("min_score", 0.2)

        result: dict[str, Any] = {
            "id":          tid,
            "description": test["description"],
            "query":       query,
            "status":      "PASS",
            "issues":      [],
        }

        try:
            # Check expected collection has result above min_score
            hits_expected, _ = _do_search(query, expected, n=3)
            top_score_expected = max((r.get("score", 0) for r in hits_expected), default=0.0)
            result["expected_collection"] = expected
            result["expected_top_score"]  = round(top_score_expected, 4)
            result["expected_hits"]       = len(hits_expected)

            if top_score_expected < min_score:
                result["status"] = "FAIL"
                result["issues"].append(
                    f"Expected '{expected}' to have score ≥ {min_score} "
                    f"for query '{query}', got {top_score_expected:.3f}"
                )
                failed += 1
            else:
                # Check must_not_be_in collection does NOT have high-score result
                if must_not_be:
                    hits_forbidden, _ = _do_search(query, must_not_be, n=3)
                    top_score_forbidden = max(
                        (r.get("score", 0) for r in hits_forbidden), default=0.0
                    )
                    result["forbidden_collection"] = must_not_be
                    result["forbidden_top_score"]  = round(top_score_forbidden, 4)
                    result["forbidden_hits"]       = len(hits_forbidden)

                    if top_score_forbidden > top_score_expected * 0.8:
                        result["status"] = "WARN"
                        result["issues"].append(
                            f"'{must_not_be}' returned competitive score "
                            f"({top_score_forbidden:.3f}) — possible collection pollution"
                        )
                        warnings += 1
                    else:
                        passed += 1
                else:
                    passed += 1

        except Exception as exc:
            result["status"] = "ERROR"
            result["issues"].append(f"Exception during test: {exc}")
            failed += 1
            logger.warning("Smoke test %s error: %s", tid, exc)

        results.append(result)
        _log_result(result)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    report = {
        "total":      len(SMOKE_TESTS),
        "passed":     passed,
        "failed":     failed,
        "warnings":   warnings,
        "elapsed_ms": elapsed_ms,
        "timestamp":  time.strftime("%Y-%m-%dT%H:%M:%S"),
        "results":    results,
    }

    _last_results = report
    logger.info(
        "Smoke tests complete: %d passed / %d failed / %d warnings (%.0f ms)",
        passed, failed, warnings, elapsed_ms,
    )
    return report


def get_last_results() -> dict[str, Any] | None:
    """Return the most recent smoke test report (None if never run)."""
    return _last_results


def _do_search(query: str, collection: str, n: int) -> tuple[list[dict], float]:
    """Internal search — bypasses access policy (smoke tests run as system)."""
    import time as _time
    t0 = _time.perf_counter()
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        results = kb.search(query, collection_name=collection, n_results=n)
        elapsed = (_time.perf_counter() - t0) * 1000
        return (results if isinstance(results, list) else []), round(elapsed, 1)
    except Exception as exc:
        elapsed = (_time.perf_counter() - t0) * 1000
        logger.warning("Smoke test search error (%s): %s", collection, exc)
        return [], round(elapsed, 1)


def _log_result(result: dict[str, Any]) -> None:
    status = result["status"]
    icon   = {"PASS": "✓", "FAIL": "✗", "WARN": "⚠", "ERROR": "!"}.get(status, "?")
    logger.info(
        "[%s] %s %s%s",
        result["id"], icon, result["description"],
        f" — {result['issues'][0]}" if result["issues"] else "",
    )
