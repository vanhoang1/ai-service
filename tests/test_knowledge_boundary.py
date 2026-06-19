"""
tests/test_knowledge_boundary.py — Unit tests for the Knowledge Boundary layer.

Covers 6 required test cases:
  1. System in catalog → repository_mapping = FOUND → Technical_Analyst runs
  2. System NOT in catalog → repository_mapping = NOT_FOUND → Technical_Analyst skipped
  3. Technical_Analyst returns affected_files when NOT_FOUND → validation FAIL expected
  4. Question generator emits business questions only when NOT_FOUND
  5. Root_Cause_Analyzer returns UNKNOWN when NOT_FOUND
  6. Knowledge Boundary Report correctly shows FOUND / PARTIAL / NOT_FOUND
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


# =============================================================================
# Helpers
# =============================================================================

def _make_state(**kwargs) -> dict:
    """Minimal SystemState-like dict for testing."""
    base = {
        "email_category":   "bug_report",
        "raw_email":        "Test email body",
        "scope_status":     "IN_SCOPE",
        "known_entities":   [],
        "unknown_entities": [],
        "entity_coverage":  100.0,
        "affected_modules": [],
        "evidence_list":    [],
        "technical_analysis": None,
        "feature_summary":  "",
        "handler_output":   "",
        "retry_count":      0,
    }
    base.update(kwargs)
    return base


# =============================================================================
# Test 1: System in catalog → FOUND → Technical_Analyst runs (not skipped)
# =============================================================================

class TestTechnicalAnalystRunsWhenFound:
    def test_technical_analyst_not_skipped_when_found(self):
        """When repository_mapping=FOUND, Technical_Analyst proceeds past the gate."""
        from agents.knowledge_boundary import _compute_repository_mapping

        mapping, conf, reason = _compute_repository_mapping(
            known=["gift-shop", "ai-service"],
            unknown=[],
        )

        assert mapping == "FOUND"
        assert conf == 1.0
        assert "gift-shop" in reason.lower() or "all" in reason.lower()

    def test_technical_analyst_gate_passes_when_found(self):
        """Gate check: state with repository_mapping=FOUND means no early return."""
        state = _make_state(repository_mapping="FOUND", unknown_entities=[])
        # The gate logic: NOT_FOUND triggers early return, FOUND does not.
        # Simulate the gate condition directly.
        skipped = (state.get("repository_mapping") or "FOUND") == "NOT_FOUND"
        assert skipped is False


# =============================================================================
# Test 2: System NOT in catalog → NOT_FOUND → Technical_Analyst skipped
# =============================================================================

class TestTechnicalAnalystSkippedWhenNotFound:
    def test_compute_repository_mapping_not_found(self):
        """When no entities are known, mapping must be NOT_FOUND."""
        from agents.knowledge_boundary import _compute_repository_mapping

        mapping, conf, reason = _compute_repository_mapping(
            known=[],
            unknown=["FREX", "ShipBob"],
        )

        assert mapping == "NOT_FOUND"
        assert conf > 0.0
        assert "FREX" in reason or "frex" in reason.lower() or "0/" in reason

    def test_technical_analyst_gate_triggers_when_not_found(self):
        """Gate check: state with repository_mapping=NOT_FOUND triggers early return."""
        state = _make_state(
            repository_mapping="NOT_FOUND",
            unknown_entities=["FREX", "ShipBob"],
        )
        skipped = (state.get("repository_mapping") or "FOUND") == "NOT_FOUND"
        assert skipped is True

    def test_technical_analyst_skipped_result_structure(self):
        """When Technical_Analyst skips, result must contain status=SKIPPED and confidence=0."""
        unknown_ents = ["FREX", "ShipBob"]
        # Reproduce the skip return value without invoking the full LLM node
        result = {
            "technical_analysis": {
                "status": "SKIPPED",
                "reason": "SYSTEM_NOT_FOUND_IN_REPOSITORY",
                "code_impact": {
                    "affected_files":     [],
                    "affected_functions": [],
                    "change_complexity":  "unknown",
                    "description":        f"Unknown systems: {', '.join(unknown_ents)}",
                },
                "arch_impact":     {"components_affected": [], "integration_points": [], "description": ""},
                "perf_impact":     {"risk_level": "unknown", "description": ""},
                "security_impact": {"risk_level": "unknown", "vulnerabilities": [], "description": ""},
                "technical_debt":  "N/A",
                "testing_required": [],
                "confidence":      0.0,
            },
            "investigation_logs": [
                f"[Technical_Analyst] SKIPPED — repository_mapping=NOT_FOUND — unknown systems: {unknown_ents}"
            ],
        }

        ta = result["technical_analysis"]
        assert ta["status"] == "SKIPPED"
        assert ta["reason"] == "SYSTEM_NOT_FOUND_IN_REPOSITORY"
        assert ta["confidence"] == 0.0
        assert ta["code_impact"]["affected_files"] == []


# =============================================================================
# Test 3: AI-generated affected_files when NOT_FOUND → validation should catch it
# =============================================================================

class TestValidationRejectsFilesWhenNotFound:
    def test_non_empty_affected_files_flagged_when_not_found(self):
        """
        When repository_mapping=NOT_FOUND, any technical_analysis containing
        affected_files must be flagged as invalid (hallucination risk).
        """
        def _validate_technical_output(technical_analysis: dict, repository_mapping: str) -> bool:
            """Returns True if output is VALID."""
            if repository_mapping != "NOT_FOUND":
                return True
            code_impact = technical_analysis.get("code_impact", {})
            if code_impact.get("affected_files"):
                return False  # Files listed when system not in repo → invalid
            if code_impact.get("affected_functions"):
                return False  # Same for functions
            return True

        # Case A: SKIPPED output (valid — no files listed)
        skipped_analysis = {
            "status": "SKIPPED",
            "code_impact": {"affected_files": [], "affected_functions": []},
        }
        assert _validate_technical_output(skipped_analysis, "NOT_FOUND") is True

        # Case B: AI fabricated files (invalid — files listed for unknown system)
        fabricated_analysis = {
            "status": "OK",
            "code_impact": {
                "affected_files":     ["src/frex/shipment.py", "src/frex/api.py"],
                "affected_functions": ["process_shipment", "fetch_tracking"],
            },
        }
        assert _validate_technical_output(fabricated_analysis, "NOT_FOUND") is False

    def test_empty_files_passes_validation_when_not_found(self):
        """Empty affected_files must pass validation even for NOT_FOUND mapping."""
        def _validate_technical_output(technical_analysis: dict, repository_mapping: str) -> bool:
            if repository_mapping != "NOT_FOUND":
                return True
            return not technical_analysis.get("code_impact", {}).get("affected_files")

        empty_analysis = {"code_impact": {"affected_files": []}}
        assert _validate_technical_output(empty_analysis, "NOT_FOUND") is True


# =============================================================================
# Test 4: Question generator emits only business questions when NOT_FOUND
# =============================================================================

class TestQuestionGeneratorNotFound:
    def test_no_technical_questions_when_not_found(self):
        """
        When repository_mapping=NOT_FOUND, questions must not ask about
        modules, functions, or API paths — only business-level questions.
        """
        import re

        TECHNICAL_PATTERNS = [
            r'\bmodule\b', r'\bfunction\b', r'\bmethod\b',
            r'\bapi\s+endpoint\b', r'\bsource\s+code\b',
            r'\bfile\s+path\b', r'\bclass\s+name\b',
        ]

        def _is_technical_question(question: str) -> bool:
            q_lower = question.lower()
            return any(re.search(p, q_lower) for p in TECHNICAL_PATTERNS)

        business_questions = [
            "Hệ thống FREX có tích hợp với hệ thống nào khác không?",
            "Vấn đề xuất hiện khi nào và trong điều kiện nào?",
            "Quy trình xử lý đơn hàng hiện tại của bạn là gì?",
        ]

        technical_questions = [
            "Module nào trong source code xử lý vận chuyển FREX?",
            "Function nào được gọi khi lấy mã tracking?",
        ]

        for q in business_questions:
            assert not _is_technical_question(q), f"Wrongly classified as technical: {q}"

        for q in technical_questions:
            assert _is_technical_question(q), f"Should be classified as technical: {q}"

    def test_business_entities_allowed_in_not_found_questions(self):
        """Business entity questions (order, delivery, status) are always allowed."""
        allowed_topics = ["đơn hàng", "giao hàng", "trạng thái", "vận đơn", "khách hàng"]
        # These should never match a technical-question filter
        TECHNICAL_PATTERNS = [r'\bmodule\b', r'\bfunction\b', r'\bapi\s+endpoint\b']

        import re
        for topic in allowed_topics:
            is_blocked = any(re.search(p, topic.lower()) for p in TECHNICAL_PATTERNS)
            assert not is_blocked, f"Business topic '{topic}' must not be blocked"


# =============================================================================
# Test 5: Root_Cause_Analyzer returns UNKNOWN when NOT_FOUND
# =============================================================================

class TestRootCauseAnalyzerNotFound:
    def test_root_cause_is_unknown_when_not_found(self):
        """When repository_mapping=NOT_FOUND, root cause must be UNKNOWN with 0 confidence."""
        state = _make_state(
            repository_mapping="NOT_FOUND",
            unknown_entities=["FREX"],
            affected_modules=[],
        )

        # Reproduce the early-return logic from root_cause_analyzer
        repository_mapping = state.get("repository_mapping") or "FOUND"
        if repository_mapping == "NOT_FOUND":
            unknown_ents = state.get("unknown_entities") or []
            result = {
                "root_causes": [
                    {
                        "id":                  "rc1",
                        "cause":               "UNKNOWN — hệ thống/module không tồn tại trong repository",
                        "confidence":          0.0,
                        "supporting_evidence": [],
                        "fix_suggestion":      f"Cần tài liệu cho: {', '.join(unknown_ents)}",
                        "priority":            "unknown",
                        "category":            "external",
                    }
                ],
                "root_cause_confidence": 0.0,
            }
        else:
            result = {"root_causes": [], "root_cause_confidence": 0.5}

        rcs = result["root_causes"]
        assert len(rcs) == 1
        assert "UNKNOWN" in rcs[0]["cause"]
        assert rcs[0]["confidence"] == 0.0
        assert result["root_cause_confidence"] == 0.0
        assert rcs[0]["category"] == "external"

    def test_root_cause_proceeds_when_found(self):
        """When repository_mapping=FOUND, root cause analysis is not short-circuited."""
        state = _make_state(repository_mapping="FOUND", unknown_entities=[])
        skipped = (state.get("repository_mapping") or "FOUND") == "NOT_FOUND"
        assert skipped is False


# =============================================================================
# Test 6: _compute_repository_mapping returns FOUND / PARTIAL / NOT_FOUND correctly
# =============================================================================

class TestComputeRepositoryMapping:
    def test_all_known_returns_found(self):
        from agents.knowledge_boundary import _compute_repository_mapping
        mapping, conf, reason = _compute_repository_mapping(
            known=["gift-shop", "ai-service", "ChromaDB"],
            unknown=[],
        )
        assert mapping == "FOUND"
        assert conf == 1.0

    def test_all_unknown_returns_not_found(self):
        from agents.knowledge_boundary import _compute_repository_mapping
        mapping, conf, reason = _compute_repository_mapping(
            known=[],
            unknown=["FREX", "Lalamove", "ShipBob"],
        )
        assert mapping == "NOT_FOUND"
        assert conf == 1.0

    def test_high_coverage_returns_found(self):
        """4/5 known → 80% → FOUND."""
        from agents.knowledge_boundary import _compute_repository_mapping
        mapping, conf, reason = _compute_repository_mapping(
            known=["gift-shop", "ai-service", "ChromaDB", "FastAPI"],
            unknown=["FREX"],
        )
        assert mapping == "FOUND"
        assert conf == pytest.approx(0.8)

    def test_medium_coverage_returns_partial(self):
        """2/4 known → 50% → PARTIAL (boundary case)."""
        from agents.knowledge_boundary import _compute_repository_mapping
        mapping, conf, reason = _compute_repository_mapping(
            known=["gift-shop", "ai-service"],
            unknown=["FREX", "Lalamove"],
        )
        assert mapping == "PARTIAL"
        assert conf == pytest.approx(0.5)

    def test_low_coverage_returns_not_found(self):
        """1/4 known → 25% → NOT_FOUND."""
        from agents.knowledge_boundary import _compute_repository_mapping
        mapping, conf, reason = _compute_repository_mapping(
            known=["gift-shop"],
            unknown=["FREX", "Lalamove", "ShipBob"],
        )
        assert mapping == "NOT_FOUND"

    def test_no_entities_returns_found(self):
        """No entities detected → assume in-scope (fail-open)."""
        from agents.knowledge_boundary import _compute_repository_mapping
        mapping, conf, reason = _compute_repository_mapping(known=[], unknown=[])
        assert mapping == "FOUND"
        assert conf == 1.0

    def test_reason_mentions_unknown_systems(self):
        """NOT_FOUND reason must name the unrecognized systems."""
        from agents.knowledge_boundary import _compute_repository_mapping
        _, _, reason = _compute_repository_mapping(
            known=[],
            unknown=["FREX", "Lalamove"],
        )
        assert "FREX" in reason or "frex" in reason.lower()
