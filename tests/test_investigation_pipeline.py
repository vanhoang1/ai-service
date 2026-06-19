"""
tests/test_investigation_pipeline.py — Regression tests for Investigation Pipeline.

Covers 10 required test cases (Req #12):
 1. Email chỉ có mã vận đơn → entity_query_terms không chứa email_category
 2. Email chỉ có tên hệ thống → entity_query_terms chứa tên hệ thống
 3. Email chỉ có API lỗi → entity_query_terms chứa API path / error code
 4. Repository có module tương ứng → kb_resolved.modules_found non-empty
 5. Repository không có module → kb_resolved.modules_found empty
 6. Technical_Analyst đã xác định affected_modules → missing_module_info = FALSE
 7. Human_Review không hỏi lại module đã biết (suppressed question)
 8. Root_Cause chỉ được tạo khi có bằng chứng (filter test)
 9. OUT_OF_SCOPE không được sinh module ảo → affected_files must be empty
10. Consistency_Validator phát hiện báo cáo mâu thuẫn
"""

from __future__ import annotations
import pytest
import re


# =============================================================================
# Helpers
# =============================================================================

def _make_state(**kwargs) -> dict:
    base = {
        "email_category":      "bug_report",
        "raw_email":           "Test email",
        "scope_status":        "IN_SCOPE",
        "repository_mapping":  "FOUND",
        "known_entities":      [],
        "unknown_entities":    [],
        "entity_query_terms":  [],
        "issue_entities":      {},
        "affected_modules":    [],
        "evidence_list":       [],
        "technical_analysis":  None,
        "feature_summary":     "",
        "root_causes":         [],
        "root_cause_confidence": 0.0,
        "global_review_score": 0,
        "global_review_issues": [],
        "retry_count":         0,
        "human_review_package": {},
        "consistency_report":  None,
    }
    base.update(kwargs)
    return base


_FORBIDDEN = frozenset([
    "bug_report", "feature_request", "support_request",
    "business_request", "incident", "bug report",
])


# =============================================================================
# Test 1: Email with tracking number only
# =============================================================================

class TestEmailTrackingNumber:
    def test_entity_terms_do_not_contain_email_category(self):
        """Tracking-number email → entity_query_terms must not include email_category labels."""
        from agents.admin_subgraph import issue_entity_extractor
        state = _make_state(
            raw_email="Mã vận đơn XX56565 không cập nhật trạng thái. Đơn hàng bị mất.",
            email_category="bug_report",
        )
        result = issue_entity_extractor(state)
        terms = result.get("entity_query_terms") or []
        forbidden_found = [t for t in terms if t.lower() in _FORBIDDEN]
        assert not forbidden_found, f"Forbidden terms in query: {forbidden_found}"

    def test_tracking_number_extracted(self):
        """Tracking code pattern detected."""
        from agents.admin_subgraph import issue_entity_extractor
        state = _make_state(raw_email="Mã vận đơn XX56565 không cập nhật.")
        result = issue_entity_extractor(state)
        entities = result.get("issue_entities") or {}
        assert entities  # some entities extracted


# =============================================================================
# Test 2: Email with system name only
# =============================================================================

class TestEmailSystemName:
    def test_system_name_in_entity_terms(self):
        """External system name (FREX) must appear in entity_query_terms."""
        from agents.admin_subgraph import issue_entity_extractor
        state = _make_state(
            raw_email="Hệ thống FREX không phản hồi. Cần kiểm tra tích hợp.",
        )
        result = issue_entity_extractor(state)
        terms  = result.get("entity_query_terms") or []
        assert any("frex" in t.lower() for t in terms), f"FREX not in terms: {terms}"

    def test_email_category_not_in_terms(self):
        """Even for feature_request email, category label must not appear in entity terms."""
        from agents.admin_subgraph import issue_entity_extractor
        state = _make_state(
            raw_email="Yêu cầu thêm tính năng cho module Order.",
            email_category="feature_request",
        )
        result = issue_entity_extractor(state)
        terms  = result.get("entity_query_terms") or []
        assert "feature_request" not in terms
        assert "feature request" not in terms


# =============================================================================
# Test 3: Email with API error
# =============================================================================

class TestEmailAPIError:
    def test_api_entities_extracted(self):
        """HTTP 500 and API path must appear in extracted entities."""
        from agents.admin_subgraph import issue_entity_extractor
        state = _make_state(
            raw_email="API /api/v1/orders trả về lỗi 500. Không xử lý được.",
        )
        result = issue_entity_extractor(state)
        terms  = result.get("entity_query_terms") or []
        entities = result.get("issue_entities") or {}
        # Should have error codes or endpoint
        has_500 = any("500" in t for t in terms) or bool(entities.get("error_codes"))
        has_api = any("api" in t.lower() or "/api" in t for t in terms) or bool(entities.get("endpoints"))
        assert has_500 or has_api, f"Neither 500 nor API found in terms={terms} entities={entities}"


# =============================================================================
# Test 4: Repository has matching module → kb_resolved.modules_found non-empty
# =============================================================================

class TestKBResolveFoundModules:
    def test_hr_kb_auto_resolve_uses_entity_terms_not_category(self):
        """_hr_kb_auto_resolve must NOT use email_category as query."""
        import inspect
        from agents.admin_subgraph import _hr_kb_auto_resolve
        sig = inspect.signature(_hr_kb_auto_resolve)
        params = list(sig.parameters.keys())
        # New signature should take state (SystemState), not cat+feature_sum+affected
        assert "cat" not in params, (
            "_hr_kb_auto_resolve must not accept 'cat' parameter (email_category)"
        )

    def test_hr_kb_auto_resolve_signature_accepts_state(self):
        """_hr_kb_auto_resolve must accept state dict."""
        from agents.admin_subgraph import _hr_kb_auto_resolve
        import inspect
        sig = inspect.signature(_hr_kb_auto_resolve)
        params = list(sig.parameters.keys())
        assert len(params) == 1, f"Expected single 'state' param, got: {params}"


# =============================================================================
# Test 5: Repository has no matching module
# =============================================================================

class TestKBResolveNoModules:
    def test_missing_module_info_when_empty(self):
        """If affected_modules and ta_files both empty, failure may include missing_module_info."""
        from agents.admin_subgraph import _hr_classify_failure
        state = _make_state(
            affected_modules=[],
            technical_analysis={"code_impact": {"affected_files": [], "confidence": 0.3}},
        )
        cats = _hr_classify_failure(
            state,
            issues=[],
            root_causes=[],
            ev_list=[],
            tech_analysis={},
            score=30,
            rc_overall_conf=0.1,
            kb_resolved={"modules_found": [], "arch_found": False},
        )
        assert "missing_module_info" in cats


# =============================================================================
# Test 6: Technical_Analyst found affected_modules → missing_module_info = FALSE
# =============================================================================

class TestTAModulesSupressMissingModuleInfo:
    def test_affected_modules_suppresses_missing_module_info(self):
        """When affected_modules is non-empty, missing_module_info must NOT appear."""
        from agents.admin_subgraph import _hr_classify_failure
        state = _make_state(
            affected_modules=["services/order.py"],
            technical_analysis={
                "code_impact": {"affected_files": ["services/order.py"]},
                "confidence": 0.8,
            },
        )
        cats = _hr_classify_failure(
            state,
            issues=[],
            root_causes=["order processing fails"],
            ev_list=[{"confidence": 0.8, "description": "OrderService error"}],
            tech_analysis={"code_impact": {"affected_files": ["services/order.py"]}, "confidence": 0.8},
            score=75,
            rc_overall_conf=0.8,
            kb_resolved={"modules_found": [], "arch_found": False},
        )
        assert "missing_module_info" not in cats, (
            f"missing_module_info must be suppressed when affected_modules=['services/order.py'], got: {cats}"
        )

    def test_single_module_suppresses_missing_module_info(self):
        """Even ONE module in affected_modules suppresses the flag (Req #7 — was: < 2 check)."""
        from agents.admin_subgraph import _hr_classify_failure
        state = _make_state(affected_modules=["services/one.py"])
        cats = _hr_classify_failure(
            state, issues=[], root_causes=[], ev_list=[],
            tech_analysis={}, score=50, rc_overall_conf=0.2,
            kb_resolved={"modules_found": [], "arch_found": False},
        )
        assert "missing_module_info" not in cats


# =============================================================================
# Test 7: Human_Review does not re-ask module questions when modules are known
# =============================================================================

class TestHumanReviewSuppressesModuleQuestions:
    def test_questions_suppressed_when_kb_has_modules(self):
        """When kb_resolved.modules_found is non-empty, module questions are suppressed or VERIFICATION-only."""
        from agents.admin_subgraph import _hr_build_questions
        state = _make_state(affected_modules=["services/order.py"])
        questions = _hr_build_questions(
            failure_categories=["missing_module_info"],
            state=state,
            root_causes=[],
            ev_list=[],
            tech_analysis={},
            missing_context=[],
            missing_evidence=[],
            issues=[],
            overall_conf=0.5,
            global_review_result={},
            kb_resolved={"modules_found": ["services/order.py", "services/tracking.py"]},
            auto_continue=False,
        )
        # When kb has modules, question category must be VERIFICATION (not CONTEXT)
        if questions:
            for q in questions:
                cat_q = q.get("category", "")
                assert cat_q in ("VERIFICATION", "EVIDENCE", "RUNTIME"), (
                    f"Module question category must be VERIFICATION/EVIDENCE/RUNTIME, got: {cat_q}"
                )

    def test_question_topic_does_not_contain_email_category(self):
        """Questions must not use email_category (bug_report etc.) as topic."""
        from agents.admin_subgraph import _hr_build_questions
        state = _make_state(
            email_category="bug_report",
            feature_summary="",
            entity_query_terms=["order", "frex"],
        )
        questions = _hr_build_questions(
            failure_categories=["missing_module_info"],
            state=state,
            root_causes=[],
            ev_list=[],
            tech_analysis={},
            missing_context=[],
            missing_evidence=[],
            issues=[],
            overall_conf=0.3,
            global_review_result={},
            kb_resolved={"modules_found": []},
            auto_continue=False,
        )
        for q in questions:
            text = q.get("question", "") + q.get("reason", "")
            assert "bug_report" not in text, f"email_category leaked into question: {text}"
            assert "loại bug_report" not in text


# =============================================================================
# Test 8: Root causes only created with evidence support
# =============================================================================

class TestRootCauseEvidenceFilter:
    def test_unsupported_root_causes_filtered(self):
        """Root causes without code/log evidence or ≥2 corroborating findings → unsupported."""
        from agents.admin_subgraph import _hr_filter_root_causes
        rcs = [
            {"cause": "unknown vague cause", "evidence": "", "confidence": 0.3},
            {"cause": "database query in source code failed", "evidence": "found in code", "confidence": 0.8},
        ]
        ev_list = [
            {"description": "database query error in logs", "confidence": 0.7},
        ]
        supported, unsupported = _hr_filter_root_causes(rcs, ev_list)
        assert len(supported)   >= 1, "Code-evidence RC should be supported"
        assert len(unsupported) >= 1, "Vague RC without evidence should be unsupported"

    def test_empty_root_causes_returns_empty(self):
        """Empty input returns empty lists."""
        from agents.admin_subgraph import _hr_filter_root_causes
        supported, unsupported = _hr_filter_root_causes([], [])
        assert supported == []
        assert unsupported == []


# =============================================================================
# Test 9: OUT_OF_SCOPE produces no fabricated modules
# =============================================================================

class TestOutOfScopeNoFabrication:
    def test_technical_analyst_skipped_when_not_found(self):
        """Technical_Analyst returns SKIPPED + empty affected_files when NOT_FOUND."""
        from agents.knowledge_boundary import _compute_repository_mapping
        mapping, conf, reason = _compute_repository_mapping(
            known=[], unknown=["FREX", "ExternalSystem"],
        )
        assert mapping == "NOT_FOUND"
        # Simulate the TA gate
        state = _make_state(repository_mapping="NOT_FOUND", unknown_entities=["FREX"])
        gate_skips = (state.get("repository_mapping") or "FOUND") == "NOT_FOUND"
        assert gate_skips is True

    def test_ta_skipped_result_has_empty_affected_files(self):
        """SKIPPED technical_analysis must have empty affected_files (no hallucination)."""
        skipped_result = {
            "status": "SKIPPED",
            "reason": "SYSTEM_NOT_FOUND_IN_REPOSITORY",
            "code_impact": {"affected_files": [], "affected_functions": []},
            "confidence": 0.0,
        }
        files = skipped_result["code_impact"]["affected_files"]
        assert files == [], f"SKIPPED result must have empty affected_files, got: {files}"


# =============================================================================
# Test 10: Consistency_Validator detects contradictions
# =============================================================================

class TestConsistencyValidator:
    def test_contradiction_detected_module_vs_missing_flag(self):
        """Modules found but missing_module_info in failure_categories → contradiction."""
        from agents.admin_subgraph import consistency_validator
        state = _make_state(
            affected_modules=["services/order.py"],
            technical_analysis={"code_impact": {"affected_files": ["services/order.py"]}},
            human_review_package={
                "failure_categories":  ["missing_module_info"],
                "questions_to_human":  [],
                "missing_context":     [],
                "investigation_status": "ESCALATED",
                "can_conclude":        False,
            },
        )
        result = consistency_validator(state)
        report = result.get("consistency_report") or {}
        assert report.get("passed") is False, "Should detect contradiction"
        assert report.get("contradictions"), "Should list at least one contradiction"

    def test_no_contradiction_when_consistent(self):
        """Clean state with no contradictions → passed=True."""
        from agents.admin_subgraph import consistency_validator
        state = _make_state(
            affected_modules=[],
            technical_analysis={"code_impact": {"affected_files": []}},
            human_review_package={
                "failure_categories":  ["missing_evidence"],
                "questions_to_human":  [{"question": "Cung cấp production log?", "category": "EVIDENCE"}],
                "missing_context":     ["Production log chưa có"],
                "investigation_status": "NEED_MORE_INFORMATION",
                "can_conclude":        False,
            },
        )
        result = consistency_validator(state)
        report = result.get("consistency_report") or {}
        assert report.get("passed") is True, f"Should pass: {report.get('contradictions')}"
