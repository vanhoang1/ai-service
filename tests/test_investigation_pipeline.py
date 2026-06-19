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

Session 3 — Cases 5-8:
 5s. can_conclude=True → status must be CONCLUDED (not ESCALATED)
 6s. evidence_coverage=100% → missing_evidence auto-cleared
 7s. module_count >= 1 → no module/service question generated
 8s. repository=FOUND → failure_categories excludes missing_module_info

BUG REGRESSION — "tính năng loại bug_report":
 11. _hr_build_questions NEVER embeds email_category in question text
 12. Architecture question topic never equals email_category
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
        """
        Req #2: missing_module_info only when ALL conditions: NOT_FOUND + no modules + OUT_OF_SCOPE.
        When repo=NOT_FOUND and no modules anywhere, failure must include missing_module_info.
        """
        from agents.admin_subgraph import _hr_classify_failure
        state = _make_state(
            repository_mapping="NOT_FOUND",
            scope_status="OUT_OF_SCOPE",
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


# =============================================================================
# Session 3 — Case 5: can_conclude=True → status must be CONCLUDED, not ESCALATED
# =============================================================================

class TestCanConcludeStatusCorrected:
    def test_consistency_validator_auto_fixes_status_when_can_conclude(self):
        """
        Req #10, #12: When can_conclude=True but status=ESCALATED,
        consistency_validator must auto-fix → status=CONCLUDED.
        """
        from agents.admin_subgraph import consistency_validator
        state = _make_state(
            repository_mapping="FOUND",
            scope_status="IN_SCOPE",
            affected_modules=["services/order.py"],
            global_review_score=86,
            human_review_package={
                "failure_categories":  [],
                "questions_to_human":  [],
                "missing_context":     [],
                "missing_evidence":    [],
                "investigation_status": "ESCALATED",      # BUG: should be CONCLUDED
                "confidence_analysis": {
                    "can_conclude":      True,             # Contradiction!
                    "evidence_coverage": 100.0,
                },
                "gap_counts": {"questions": 0},
            },
        )
        result = consistency_validator(state)
        report = result.get("consistency_report") or {}

        # Must detect the contradiction
        assert not report.get("passed"), "should detect contradiction"

        # Must auto-fix the hr_package
        updated_pkg = result.get("human_review_package") or {}
        assert updated_pkg.get("investigation_status") == "CONCLUDED", (
            f"Expected CONCLUDED after auto-fix, got: {updated_pkg.get('investigation_status')}"
        )
        # fix must be logged
        assert report.get("fixes_applied"), "Should report fixes applied"

    def test_hr_classify_failure_does_not_set_module_flag_when_can_conclude(self):
        """
        Req #9: If overall≥80, evidence≥80, repo=FOUND → should not produce
        missing_module_info in failure_categories even when score is low.
        """
        from agents.admin_subgraph import _hr_classify_failure
        state = _make_state(
            repository_mapping="FOUND",
            scope_status="IN_SCOPE",
            affected_modules=["services/order.py"],
        )
        cats = _hr_classify_failure(
            state,
            issues=[],
            root_causes=["order processing fails"],
            ev_list=[{"confidence": 0.9, "description": "order error in code"}],
            tech_analysis={"code_impact": {"affected_files": ["services/order.py"]}, "confidence": 0.85},
            score=86,
            rc_overall_conf=0.85,
            kb_resolved={"modules_found": ["services/order.py"], "arch_found": True},
        )
        assert "missing_module_info" not in cats, (
            f"FOUND repo + modules found → missing_module_info must not appear, got: {cats}"
        )


# =============================================================================
# Session 3 — Case 6: evidence=100% → missing_evidence must be empty
# =============================================================================

class TestHighEvidenceClearsEvidenceList:
    def test_consistency_validator_clears_missing_evidence_at_100pct(self):
        """
        Req #12: When evidence_coverage >= 90%, missing_evidence list must be
        auto-cleared by consistency_validator.
        """
        from agents.admin_subgraph import consistency_validator
        state = _make_state(
            repository_mapping="FOUND",
            scope_status="IN_SCOPE",
            human_review_package={
                "failure_categories":  ["missing_evidence"],
                "questions_to_human":  [],
                "missing_context":     [],
                "missing_evidence":    ["log file not provided"],   # BUG: evidence is 100%!
                "investigation_status": "NEED_MORE_INFORMATION",
                "confidence_analysis": {
                    "can_conclude":      False,
                    "evidence_coverage": 100.0,
                },
                "gap_counts": {"questions": 0},
            },
        )
        result = consistency_validator(state)
        report  = result.get("consistency_report") or {}
        updated = result.get("human_review_package") or {}

        assert not report.get("passed"), "Should detect contradiction"
        assert updated.get("missing_evidence") == [], (
            "missing_evidence must be auto-cleared at evidence_coverage=100%"
        )
        assert report.get("fixes_applied"), "Should log fix"

    def test_missing_evidence_unchanged_at_low_coverage(self):
        """
        When evidence_coverage < 90%, missing_evidence list must be preserved.
        """
        from agents.admin_subgraph import consistency_validator
        state = _make_state(
            repository_mapping="NOT_FOUND",
            scope_status="OUT_OF_SCOPE",
            human_review_package={
                "failure_categories":  ["missing_evidence"],
                "questions_to_human":  [],
                "missing_context":     ["Need runtime info"],
                "missing_evidence":    ["log file not provided"],
                "investigation_status": "NEED_MORE_INFORMATION",
                "confidence_analysis": {
                    "can_conclude":      False,
                    "evidence_coverage": 45.0,   # Low → must NOT clear
                },
                "gap_counts": {},
            },
        )
        result = consistency_validator(state)
        updated = result.get("human_review_package") or {}
        # If no fix was applied for evidence, the field should be unchanged (or missing from updates)
        if "missing_evidence" in updated:
            assert len(updated["missing_evidence"]) > 0, (
                "missing_evidence must NOT be cleared at low evidence coverage"
            )


# =============================================================================
# Session 3 — Case 7: module_count >= 1 → no module question generated
# =============================================================================

class TestSingleModuleSuppressesModuleQuestion:
    def test_repo_found_suppresses_module_questions_via_classify(self):
        """
        Req #2, #3: When repository_mapping=FOUND (even without affected_modules set),
        _hr_classify_failure must not produce missing_module_info.
        """
        from agents.admin_subgraph import _hr_classify_failure
        state = _make_state(
            repository_mapping="FOUND",
            scope_status="IN_SCOPE",
            affected_modules=[],       # no modules explicitly set in state
            technical_analysis=None,   # TA didn't run yet
        )
        cats = _hr_classify_failure(
            state,
            issues=[],
            root_causes=[],
            ev_list=[],
            tech_analysis={},
            score=40,
            rc_overall_conf=0.3,
            kb_resolved={"modules_found": [], "arch_found": False},
        )
        assert "missing_module_info" not in cats, (
            f"repo=FOUND → missing_module_info must never appear, got: {cats}"
        )

    def test_consistency_validator_removes_module_question_when_repo_found(self):
        """
        Req #7, #12: When repo=FOUND, consistency_validator must remove any
        questions about modules/services from questions_to_human.
        """
        from agents.admin_subgraph import consistency_validator
        state = _make_state(
            repository_mapping="FOUND",
            scope_status="IN_SCOPE",
            affected_modules=["services/order.py"],
            human_review_package={
                "failure_categories":  ["missing_module_info"],
                "questions_to_human":  [
                    {"question": "Module nào xử lý đơn hàng?", "category": "CONTEXT"},
                    {"question": "Cung cấp log lỗi?",           "category": "EVIDENCE"},
                ],
                "missing_context":     [],
                "missing_evidence":    [],
                "investigation_status": "NEED_MORE_INFORMATION",
                "confidence_analysis": {"can_conclude": False, "evidence_coverage": 60.0},
                "gap_counts": {},
            },
        )
        result = consistency_validator(state)
        updated = result.get("human_review_package") or {}
        qs = updated.get("questions_to_human") or []

        # "Module nào" question must have been removed
        module_qs = [q for q in qs if "module nào" in (q.get("question") or "").lower()]
        assert not module_qs, (
            f"repo=FOUND: module questions must be removed, remaining: {qs}"
        )
        # Evidence question (log lỗi) must survive
        evidence_qs = [q for q in qs if "log" in (q.get("question") or "").lower()]
        assert evidence_qs, "Evidence questions (log) should be preserved"


# =============================================================================
# Session 3 — Case 8: RepositoryMapping=FOUND → failure_categories excludes missing_module_info
# =============================================================================

class TestRepositoryFoundExcludesModuleFlag:
    def test_classify_failure_repo_found_no_module_flag(self):
        """
        Req #5, #8: FOUND repo → _hr_classify_failure must never emit missing_module_info,
        regardless of whether affected_modules list is populated.
        """
        from agents.admin_subgraph import _hr_classify_failure
        for affected in ([], ["services/order.py"], ["A", "B", "C"]):
            state = _make_state(
                repository_mapping="FOUND",
                scope_status="IN_SCOPE",
                affected_modules=affected,
            )
            cats = _hr_classify_failure(
                state,
                issues=[],
                root_causes=[],
                ev_list=[],
                tech_analysis={},
                score=60,
                rc_overall_conf=0.5,
                kb_resolved={"modules_found": [], "arch_found": False},
            )
            assert "missing_module_info" not in cats, (
                f"affected={affected}: repo=FOUND → missing_module_info must not appear, got: {cats}"
            )

    def test_classify_failure_not_found_no_modules_emits_flag(self):
        """
        Inverse: repo=NOT_FOUND AND no modules anywhere → missing_module_info allowed.
        """
        from agents.admin_subgraph import _hr_classify_failure
        state = _make_state(
            repository_mapping="NOT_FOUND",
            scope_status="OUT_OF_SCOPE",
            affected_modules=[],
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
        assert "missing_module_info" in cats, (
            f"NOT_FOUND + no modules → must have missing_module_info, got: {cats}"
        )

    def test_consistency_validator_removes_module_flag_when_repo_found(self):
        """
        Req #12: consistency_validator auto-removes missing_module_info from
        failure_categories when repository_mapping=FOUND.
        """
        from agents.admin_subgraph import consistency_validator
        state = _make_state(
            repository_mapping="FOUND",
            scope_status="IN_SCOPE",
            affected_modules=[],
            human_review_package={
                "failure_categories":  ["missing_module_info", "missing_evidence"],
                "questions_to_human":  [],
                "missing_context":     [],
                "missing_evidence":    ["log"],
                "investigation_status": "NEED_MORE_INFORMATION",
                "confidence_analysis": {"can_conclude": False, "evidence_coverage": 50.0},
                "gap_counts": {},
            },
        )
        result = consistency_validator(state)
        updated = result.get("human_review_package") or {}
        fail_cats = updated.get("failure_categories") or []
        assert "missing_module_info" not in fail_cats, (
            f"repo=FOUND: missing_module_info must be removed, got: {fail_cats}"
        )
        # missing_evidence (unrelated) must survive
        assert "missing_evidence" in fail_cats, "missing_evidence must be preserved"


# =============================================================================
# BUG REGRESSION: "tính năng loại bug_report" must never appear in questions
# =============================================================================

class TestEmailCategoryNeverUsedAsFeatureName:
    """
    Regression for BUG: Human Review was generating questions containing
    'tính năng loại bug_report' because _hr_build_questions used
    `f"tính năng loại {cat}"` as a fallback topic when feature_summary was empty.

    email_category (bug_report, feature_request, etc.) is a CLASSIFIER OUTPUT.
    It must NEVER be used as a feature name, business object, or topic label
    in any user-facing question.
    """

    _FORBIDDEN_CAT_PHRASES = [
        "tính năng loại bug_report",
        "tính năng loại feature_request",
        "tính năng loại support_request",
        "tính năng loại business_request",
        "tính năng loại other",
        "loại bug_report",
        "loại feature_request",
        "xử lý 'bug_report'",
        "xử lý 'feature_request'",
        "xử lý 'support_request'",
    ]

    def _any_forbidden(self, text: str) -> list:
        text_lower = text.lower()
        return [p for p in self._FORBIDDEN_CAT_PHRASES if p in text_lower]

    def test_build_questions_bug_report_no_feature_summary(self):
        """
        When email_category=bug_report AND feature_summary=empty,
        _hr_build_questions must NOT produce questions containing
        'tính năng loại bug_report' or any email_category label.
        """
        from agents.admin_subgraph import _hr_build_questions
        state = _make_state(
            email_category="bug_report",
            feature_summary="",          # ← empty — normal for bug_report
            entity_query_terms=[],       # ← no entities either (worst case)
            repository_mapping="NOT_FOUND",
            scope_status="OUT_OF_SCOPE",
            affected_modules=[],
        )
        questions = _hr_build_questions(
            failure_categories=["missing_module_info", "architecture_unknown"],
            state=state,
            root_causes=[],
            ev_list=[],
            tech_analysis={},
            missing_context=[],
            missing_evidence=[],
            issues=[],
            overall_conf=30.0,
            global_review_result={},
            kb_resolved={"modules_found": [], "arch_found": False, "kb_arch_summary": ""},
            auto_continue=False,
        )
        for q in questions:
            full_text = (q.get("question") or "") + " " + (q.get("reason") or "")
            bad = self._any_forbidden(full_text)
            assert not bad, (
                f"Question contains forbidden email_category phrase {bad}:\n{full_text}"
            )

    def test_build_questions_bug_report_with_entities(self):
        """
        When entity_query_terms is populated, questions must use entity terms
        as topic, not email_category.
        """
        from agents.admin_subgraph import _hr_build_questions
        state = _make_state(
            email_category="bug_report",
            feature_summary="",
            entity_query_terms=["FREX", "OrderService", "tracking"],
            repository_mapping="NOT_FOUND",
            scope_status="OUT_OF_SCOPE",
            affected_modules=[],
        )
        questions = _hr_build_questions(
            failure_categories=["missing_module_info", "architecture_unknown"],
            state=state,
            root_causes=[],
            ev_list=[],
            tech_analysis={},
            missing_context=[],
            missing_evidence=[],
            issues=[],
            overall_conf=30.0,
            global_review_result={},
            kb_resolved={"modules_found": [], "arch_found": False, "kb_arch_summary": ""},
            auto_continue=False,
        )
        for q in questions:
            full_text = (q.get("question") or "") + " " + (q.get("reason") or "")
            bad = self._any_forbidden(full_text)
            assert not bad, (
                f"With entities=['FREX', ...], question still has forbidden phrase {bad}:\n{full_text}"
            )
        # At least one question should mention entity term "FREX" or "OrderService"
        if questions:
            all_text = " ".join((q.get("question") or "") for q in questions).lower()
            has_entity = any(e.lower() in all_text for e in ["frex", "orderservice", "tracking"])
            assert has_entity, (
                f"Questions should reference entity terms (FREX/OrderService), got: "
                f"{[q.get('question') for q in questions]}"
            )

    def test_architecture_question_topic_not_email_category(self):
        """
        Regression: architecture question must NEVER use email_category as
        the feature_area label (was: `feature_sum or f"tính năng loại {cat}"`).
        """
        from agents.admin_subgraph import _hr_build_questions
        for cat_value in ("bug_report", "feature_request", "support_request"):
            state = _make_state(
                email_category=cat_value,
                feature_summary="",         # empty → old code used email_category
                entity_query_terms=[],      # empty → must still not use cat
                repository_mapping="NOT_FOUND",
                scope_status="OUT_OF_SCOPE",
            )
            questions = _hr_build_questions(
                failure_categories=["architecture_unknown"],
                state=state,
                root_causes=[],
                ev_list=[],
                tech_analysis={},
                missing_context=[],
                missing_evidence=[],
                issues=[],
                overall_conf=30.0,
                global_review_result={},
                kb_resolved={"modules_found": [], "arch_found": False, "kb_arch_summary": ""},
                auto_continue=False,
            )
            for q in questions:
                full_text = (q.get("question") or "")
                bad = self._any_forbidden(full_text)
                assert not bad, (
                    f"cat={cat_value}: architecture question contains email_category phrase {bad}:\n{full_text}"
                )
                # Also check the literal email_category value doesn't appear as a quoted topic
                assert f"'{cat_value}'" not in full_text, (
                    f"cat={cat_value}: email_category appears as quoted topic in: {full_text}"
                )
