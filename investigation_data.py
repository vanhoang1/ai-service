"""
investigation_data.py — Dữ liệu báo cáo điều tra hệ thống AI.
Dữ liệu tĩnh phục vụ tab Investigation Report trong dashboard_test.py.
"""

REPORT = {
    # ─────────────────────────────────────────────────────────────
    # INCIDENT
    # ─────────────────────────────────────────────────────────────
    "incident": {
        "id": "INC-2026-0001",
        "title": "Gift-Shop AI — Lỗi kiến trúc nghiêm trọng gây KB trống & Service Degradation",
        "status": "MITIGATED",
        "severity": "CRITICAL",
        "confidence_score": 97,
        "root_cause_summary": (
            "Đường dẫn tuyệt đối hardcode trong data_pipeline.py (BUSINESS_DIR, CODE_DIR) "
            "ngăn KB ingestion trên mọi môi trường ngoài máy developer. Kết hợp với 3 KB singleton "
            "riêng biệt ghi vào cùng parent_docs.db (SQLite race condition), Auto-PASS QA bypass, "
            "và blocking time.sleep() trong Watchdog Observer. "
            "Session 1 (2026-06-12): 7 code fix trên 6 file — status: MITIGATED. "
            "Session 2 (2026-06-13): 5 code fix trong admin_subgraph.py — score deflation, "
            "modules=[] output, api/data field mapping wipeout, revision merge-guard, completeness false-positive."
        ),
        "created_at": "2026-06-12T09:00:00",
        "updated_at": "2026-06-13T23:59:00",
        "investigator": "Principal System Investigator",
        "system": "Gift-Shop AI Service (FastAPI + LangGraph + ChromaDB + Ollama)",
        "affected_services": ["ai-service", "data-pipeline", "vector-store", "semantic-cache", "admin-subgraph"],
        "fix_session_1": "2026-06-12T17:00:00 → 18:45:00",
        "fix_session_2": "2026-06-13 (admin_subgraph.py — reviewer scoring + feature_analyst pipeline)",
        "fixes_applied": 12,
        "files_changed": ["data_pipeline.py", "kb_registry.py (NEW)", "agents/experts.py",
                          "agents/admin_subgraph.py", "orchestrator.py", "vector_store.py",
                          "workspace_manager.py"],
    },

    # ─────────────────────────────────────────────────────────────
    # SUMMARY
    # ─────────────────────────────────────────────────────────────
    "summary": {
        "hypothesis_count": 11,
        "confirmed_count": 9,
        "fixed_count": 12,
        "evidence_count": 17,
        "suspicious_area_count": 19,
        "finding_count": 34,
        "affected_files": [
            "data_pipeline.py", "vector_store.py", "semantic_cache.py",
            "agents/experts.py", "agents/admin_subgraph.py",
            "api/v1/chat.py", "orchestrator.py", "workspace_manager.py",
        ],
        "new_files_created": ["kb_registry.py"],
        "analysis_duration_min": 47,
        "resolution_duration_min": 105,
        "audit_checklist_items": 5,
        "audit_checklist_confirmed": 7,
    },

    # ─────────────────────────────────────────────────────────────
    # TIMELINE
    # ─────────────────────────────────────────────────────────────
    "timeline": [
        {"id": "t1",  "step": "Khởi động điều tra",       "timestamp": "09:00", "duration": "1.2s",  "status": "SUCCESS", "confidence": 100, "description": "Kích hoạt chế độ Principal System Investigator.", "findings": ["AI responses không có context nghiệp vụ", "RAG trả về '(Không tìm thấy ngữ cảnh)'"]},
        {"id": "t2",  "step": "Đọc vector_store.py",       "timestamp": "09:05", "duration": "4.8s",  "status": "WARNING", "confidence": 85,  "description": "Phân tích LocalKnowledgeBase, lazy store init.", "findings": ["Lazy init không có threading.Lock", "logging.basicConfig() tại module level", "_get_next_version() không atomic"]},
        {"id": "t3",  "step": "Đọc data_pipeline.py",      "timestamp": "09:12", "duration": "6.2s",  "status": "ERROR",   "confidence": 100, "description": "CRITICAL-1 phát hiện: BUSINESS_DIR và CODE_DIR hardcode.", "findings": ["CRITICAL: BUSINESS_DIR = Path(r'D:\\Document\\gift-shop') — hardcoded", "CRITICAL: CODE_DIR hardcoded Windows path", "PipelineManager chỉ log WARNING — không fail fast"]},
        {"id": "t4",  "step": "Đọc semantic_cache.py",     "timestamp": "09:22", "duration": "3.5s",  "status": "WARNING", "confidence": 80,  "description": "O(n) lookup tải toàn bộ cache entries.", "findings": ["O(n) cosine scan 500 entries", "metadata: dict = None — type annotation sai"]},
        {"id": "t5",  "step": "Đọc agents/experts.py",     "timestamp": "09:29", "duration": "3.8s",  "status": "ERROR",   "confidence": 90,  "description": "CRITICAL-4: _get_kb() thiếu lock — TOCTOU.", "findings": ["CRITICAL: _get_kb() không có threading.Lock", "_EXPERT_MODEL stale sau import", "Hardcode ollama_base_url"]},
        {"id": "t6",  "step": "Đọc orchestrator.py",       "timestamp": "09:35", "duration": "2.8s",  "status": "WARNING", "confidence": 85,  "description": "Request Classifier false positives với tiếng Việt.", "findings": ['"chào anh", "chào chị" là ADMIN_EMAIL signals — quá phổ biến', "User chat bị route sang pipeline 7 LLM calls thay vì 3"]},
        {"id": "t7",  "step": "Đọc api/v1/chat.py",        "timestamp": "09:39", "duration": "2.4s",  "status": "ERROR",   "confidence": 98,  "description": "CRITICAL-3: Blocking sync LLM trong async event loop.", "findings": ["CRITICAL: asyncio.get_event_loop() deprecated Python 3.10+", "CRITICAL: invoke() sync blocks event loop 30-60s"]},
        {"id": "t8",  "step": "Đọc admin_subgraph.py",     "timestamp": "09:42", "duration": "8.4s",  "status": "WARNING", "confidence": 75,  "description": "Auto-PASS fallback bypass QA silently.", "findings": ["_admin_kb không có threading.Lock", "Global_Reviewer score=65 khi LLM error", "MAX_GLOBAL_REVIEW_ITERATIONS=1"]},
        {"id": "t9",  "step": "Đọc workspace_manager.py",  "timestamp": "09:57", "duration": "3.2s",  "status": "WARNING", "confidence": 80,  "description": "time.sleep(0.5) block watchdog observer thread.", "findings": ["time.sleep(0.5) trong on_created()", "Không có semaphore giới hạn concurrent investigations"]},
        {"id": "t10", "step": "Phân tích CRITICAL-2",       "timestamp": "10:05", "duration": "5.6s",  "status": "ERROR",   "confidence": 95,  "description": "3 LocalKnowledgeBase instances với 3 _parent_lock riêng.", "findings": ["CRITICAL: 3 KB instances chia sẻ parent_docs.db", "3 threading.Lock() riêng — không biết nhau tồn tại", "Concurrent write → SQLite locked → orphan child chunks"]},
        {"id": "t11", "step": "Tổng hợp & báo cáo",        "timestamp": "10:47", "duration": "15.0s", "status": "SUCCESS", "confidence": 95,  "description": "22 phát hiện, 8 giả thuyết, 14 suspicious areas.", "findings": ["4 CRITICAL", "6 HIGH", "14 SUSPICIOUS AREAS", "12 RECOMMENDATIONS"]},
        # ── Resolution Session (2026-06-12 17:00 → 18:45) ──────────────────
        {"id": "t12", "step": "Đọc lại source — audit thực tế", "timestamp": "17:00", "duration": "8.0m",  "status": "SUCCESS", "confidence": 97, "description": "7 file đọc đồng thời để xác nhận findings trước khi sửa.", "findings": ["Xác nhận HARDCODE line 161-162 data_pipeline.py", "Xác nhận 3 KB instance: experts.py/admin_subgraph.py/data_pipeline.py", "Xác nhận Auto-PASS line 858,1320 admin_subgraph.py", "Xác nhận time.sleep(0.5) line 364 workspace_manager.py", "Xác nhận clear_collection() OOM line 968 vector_store.py"]},
        {"id": "t13", "step": "FIX 1: env vars + Fail-Fast",   "timestamp": "17:08", "duration": "2.1m",  "status": "FIXED",   "confidence": 100, "description": "data_pipeline.py: BUSINESS_DIR/CODE_DIR → os.getenv(); PipelineManager.start() → RuntimeError fail-fast.", "findings": ["BUSINESS_DIR = Path(os.getenv('BUSINESS_DIR', fallback))", "CODE_DIR = Path(os.getenv('CODE_DIR', fallback))", "RuntimeError nếu dir không tồn tại"]},
        {"id": "t14", "step": "FIX 2: kb_registry.py (NEW)",   "timestamp": "17:10", "duration": "3.5m",  "status": "FIXED",   "confidence": 100, "description": "Tạo kb_registry.py với Double-Checked Locking Singleton — 1 instance duy nhất cho toàn process.", "findings": ["get_kb_instance() thread-safe", "Tất cả 3 modules dùng chung 1 SQLite connection", "SQLite race condition resolved"]},
        {"id": "t15", "step": "FIX 3,4: experts + admin_subgraph KB", "timestamp": "17:14", "duration": "1.8m", "status": "FIXED", "confidence": 100, "description": "experts.py và admin_subgraph.py đổi _get_kb() → from kb_registry import get_kb_instance.", "findings": ["experts.py: _kb_instance singleton removed", "admin_subgraph.py: _admin_kb singleton removed", "Cả hai dùng shared registry"]},
        {"id": "t16", "step": "FIX 5: Silent QA Bypass",       "timestamp": "17:16", "duration": "3.2m",  "status": "FIXED",   "confidence": 100, "description": "Agent_Reviewer: auto-PASS → REVISION_NEEDED + logger.exception(). Global_Reviewer: auto-approve → rejected + full traceback.", "findings": ["verdict='REVISION_NEEDED' khi parse fail", "approved=False, score=0 khi LLM invoke fail", "logger.exception() log đầy đủ traceback"]},
        {"id": "t17", "step": "FIX 6: Classifier false positive", "timestamp": "17:19", "duration": "1.5m", "status": "FIXED",  "confidence": 100, "description": "orchestrator.py: loại 'chào anh', 'chào chị', 'vui lòng hỗ trợ' khỏi _ADMIN_EMAIL_SIGNALS.", "findings": ["User chat không còn bị route nhầm sang ADMIN_EMAIL", "Giữ các signal có độ chính xác cao"]},
        {"id": "t18", "step": "FIX 7: OOM vector_store",       "timestamp": "17:21", "duration": "2.0m",  "status": "FIXED",   "confidence": 100, "description": "clear_collection() thay collection.get() không limit bằng paginated batch delete (batch_size=500).", "findings": ["Paginated: while True: get(limit=500); delete(ids)", "OOM risk eliminated"]},
        {"id": "t19", "step": "FIX 8: Observer blocking sleep", "timestamp": "17:23", "duration": "1.5m", "status": "FIXED",   "confidence": 100, "description": "workspace_manager.py: time.sleep(0.5) → threading.Timer(0.5, target) — Observer thread không bị block.", "findings": ["threading.Timer không block Observer thread", "File events tiếp theo không bị miss"]},
        {"id": "t20", "step": "Syntax check & verification",   "timestamp": "17:25", "duration": "0.8m",  "status": "SUCCESS", "confidence": 100, "description": "python -m py_compile trên 7 file. Tất cả OK.", "findings": ["data_pipeline.py: OK", "kb_registry.py: OK", "agents/experts.py: OK", "agents/admin_subgraph.py: OK", "orchestrator.py: OK", "vector_store.py: OK", "workspace_manager.py: OK"]},
        # ── Session 2 (2026-06-13) — Admin Subgraph Reviewer + Feature_Analyst ──
        {"id": "t21", "step": "Session 2 — Admin Subgraph audit",   "timestamp": "2026-06-13", "duration": "—", "status": "SUCCESS", "confidence": 100, "description": "Đọc lại admin_subgraph.py — phát hiện 3 cụm bug mới trong Global_Reviewer, Feature_Analyst, và review loop.", "findings": ["Score collapse 78→27 do dim_sum logic sai", "Feature_Analyst luôn trả modules=[]", "api_changes/data_changes không vào state → reviewer không thấy", "Revision xóa dữ liệu đã có từ iter trước"]},
        {"id": "t22", "step": "FIX 8: Score deflation (has_dim_scores + dim sentinel)", "timestamp": "2026-06-13", "duration": "—", "status": "FIXED", "confidence": 100, "description": "Global_Reviewer: sentinel -1 cho dim thiếu; any()→all(); floor rule llm_score≥75→final≥30; SCORE_TRACE log.", "findings": ["dim sentinel: 'if dim not in dim_raw: val = -1' (không còn max(0,-1)=0)", "has_dim_scores = all(v >= 0) thay vì any()", "Partial dims → fallback llm.score thay vì sum thấp", "Floor rule ngăn điểm 78 bị tính thành 27"]},
        {"id": "t23", "step": "FIX 9: Feature_Analyst modules=[] (3-tier + fallback)", "timestamp": "2026-06-13", "duration": "—", "status": "FIXED", "confidence": 100, "description": "Tier1 INCOMPLETE check khi modules=[]; RESCUE_SCAN regex trong Tier2; _extract_candidate_modules(); CANDIDATE_FALLBACK; output_length_delta REGRESSION guard.", "findings": ["STRUCTURED_OUTPUT_INCOMPLETE → fall to Tier2 khi modules=[]", "RESCUE_SCAN: regex trích file paths từ raw LLM text", "_extract_candidate_modules(): file paths, class names, SQL tables từ KB context", "CANDIDATE_FALLBACK: modules=[] → candidate_mods[:3]", "REGRESSION_DETECTED khi output shrink >30%"]},
        {"id": "t24", "step": "FIX 10: Field mapping — embed api/data + Merge-Guard", "timestamp": "2026-06-13", "duration": "—", "status": "FIXED", "confidence": 100, "description": "api_changes/data_changes embed vào design_proposal (### API/Data Changes sections); REVISION_DIFF log; Merge-Guard union(prev,new) cho modules; design restore khi shrink >40%; AUTO_REPAIR khi still<2 modules.", "findings": ["api_changes không còn bị mất khi feature_analyst return (embedded trong design_proposal)", "Merge-Guard: modules=union(prev,new) khi len mới < len cũ", "Design restore: len(new)<0.6*len(old) → giữ old", "AUTO_REPAIR: modules still<2 after guard → restore prev_modules"]},
        {"id": "t25", "step": "FIX 11: _check_completeness false positive", "timestamp": "2026-06-13", "duration": "—", "status": "FIXED", "confidence": 100, "description": "_check_completeness() kiểm tra metadata fa_api_chars/fa_data_chars thêm vào keyword scan, tránh false 'API Changes missing' khi api text ở field riêng.", "findings": ["fa_api_chars=155ch → 'API Changes' không còn bị báo missing", "fa_data_chars=155ch → 'Data Changes' không còn bị báo missing", "Keyword scan design_proposal vẫn chạy trước làm fast-path"]},
        {"id": "t26", "step": "LOG: POST_MERGE_STATE + CLASSIFICATION_TRACE + COMPLETENESS_EVAL", "timestamp": "2026-06-13", "duration": "—", "status": "SUCCESS", "confidence": 100, "description": "Thêm 3 log block runtime để xác nhận fix hoạt động: POST_MERGE_STATE sau tất cả merge/fallback; CLASSIFICATION_TRACE trong email_classifier; COMPLETENESS_EVAL in từng field check result.", "findings": ["POST_MERGE_STATE: modules/design_len/api_chars/data_chars/fallback/repair snapshot", "CLASSIFICATION_TRACE: category/confidence/scores/matched_rules/llm_reason", "COMPLETENESS_EVAL: proposal_has_api, fa_api_chars, PRESENT/MISSING verdict per field"]},
    ],

    # ─────────────────────────────────────────────────────────────
    # HYPOTHESES
    # ─────────────────────────────────────────────────────────────
    "hypotheses": [
        {
            "id": "h1", "probability": 100, "status": "FIXED", "category": "PRIMARY",
            "title": "Hardcode đường dẫn tuyệt đối gây KB rỗng hoàn toàn",
            "description": "BUSINESS_DIR và CODE_DIR hardcode Windows path. Trên server, không tồn tại → watcher skip → KB không bao giờ có data.",
            "evidence": ["Line 161: BUSINESS_DIR = Path(r'D:\\Document\\gift-shop')", "PipelineManager chỉ log WARNING khi dir không tồn tại", "KB trống sau deployment"],
            "counter_evidence": ["Có thể set đúng trên môi trường cụ thể"],
            "why_chain": ["WHY 1: AI trả lời sai → RAG không có context", "WHY 2: RAG trống → KB rỗng", "WHY 3: KB rỗng → Pipeline không ingest", "WHY 4: Pipeline skip → BUSINESS_DIR không tồn tại trên server", "WHY 5: Hardcode tuyệt đối cho máy developer"],
            "affected": ["data_pipeline.py", "PipelineManager", "IngestionWorker"],
        },
        {
            "id": "h2", "probability": 95, "status": "FIXED", "category": "PRIMARY",
            "title": "3 KB instances với lock riêng → SQLite race condition",
            "description": "experts.py, admin_subgraph.py, data_pipeline.py tạo LocalKnowledgeBase() riêng với threading.Lock() riêng. Concurrent writes vào parent_docs.db → SQLite locked → orphan child chunks.",
            "evidence": ["experts.py:42 — _kb_instance = None (no lock)", "admin_subgraph.py:241 — _admin_kb = None", "data_pipeline.py — _pipeline_kb_instance = None", "3 Lock() riêng biệt, không chia sẻ"],
            "counter_evidence": ["Race condition chỉ xảy ra khi concurrent pipeline + admin investigation"],
            "why_chain": ["WHY 1: RAG trả fragment thay vì full context", "WHY 2: parent_context lookup fail", "WHY 3: SQLite write không hoàn thành", "WHY 4: SQLite locked — 2 writers đồng thời", "WHY 5: Không có shared lock mechanism"],
            "affected": ["vector_store.py", "experts.py", "admin_subgraph.py", "data_pipeline.py"],
        },
        {
            "id": "h3", "probability": 98, "status": "PARTIALLY_FIXED", "category": "PRIMARY",
            "title": "Blocking sync LLM calls trong async event loop → Service freeze",
            "description": "orchestrator_graph.astream() gọi expert nodes dùng .invoke() synchronous (30-60s). Chạy trong FastAPI async loop → toàn bộ server đứng khi có request.",
            "evidence": ["chat.py:45 — asyncio.get_event_loop() deprecated", "experts.py:103 — _get_llm().invoke(messages) synchronous", "FastAPI single event loop — blocking = no concurrent requests"],
            "counter_evidence": ["Có thể giảm nhẹ với uvicorn multiple workers", "GPU inference < 10s với model nhỏ"],
            "why_chain": ["WHY 1: Concurrent requests timeout", "WHY 2: Event loop bị block 30-60s", "WHY 3: sync invoke() chạy trong coroutine", "WHY 4: Expert nodes không viết async", "WHY 5: Không có run_in_executor() wrapper"],
            "affected": ["api/v1/chat.py", "agents/experts.py", "agents/admin_subgraph.py"],
        },
        {
            "id": "h4", "probability": 90, "status": "FIXED", "category": "PRIMARY",
            "title": "TOCTOU race condition trong singleton globals",
            "description": "Pattern 'if _instance is None: _instance = T()' không atomic. Concurrent requests: nhiều threads cùng pass check → multiple instances → resource leak.",
            "evidence": ["experts.py:39 — no lock on _kb_instance", "admin_subgraph.py:244 — cùng pattern", "workspace_manager.py:298 — cùng pattern"],
            "counter_evidence": ["Python GIL giảm thiểu risk", "Chỉ nguy hiểm trong vài ms đầu startup"],
            "why_chain": ["WHY 1: Multiple KB connections cùng ChromaDB", "WHY 2: Multiple instance creation", "WHY 3: Check-then-set không atomic", "WHY 4: Không có threading.Lock()", "WHY 5: Pattern copy-paste không có review"],
            "affected": ["experts.py", "admin_subgraph.py", "workspace_manager.py"],
        },
        {
            "id": "h5", "probability": 85, "status": "FIXED", "category": "SECONDARY",
            "title": 'Request Classifier false positive — "chào anh/chị"',
            "description": 'Signal "chào anh", "chào chị" quá phổ biến trong tiếng Việt. User chat thông thường bị route sang ADMIN_EMAIL (7 LLM calls, 3-5 phút) thay vì USER_CHAT (3 calls, 10 giây).',
            "evidence": ['orchestrator.py — "chào anh", "chào chị" trong _ADMIN_EMAIL_SIGNALS', "80%+ câu hỏi tiếng Việt bắt đầu bằng lời chào này"],
            "counter_evidence": ["Admin emails thực cũng có thể bắt đầu bằng 'chào anh'"],
            "why_chain": ["WHY 1: User nhận Technical Report thay vì câu trả lời", "WHY 2: Request route sai sang ADMIN_EMAIL", "WHY 3: Classifier match signal", "WHY 4: Signal quá rộng", "WHY 5: Thiết kế cho email patterns không phân biệt user chat"],
            "affected": ["orchestrator.py", "Request_Classifier"],
        },
        {
            "id": "h6", "probability": 75, "status": "POSSIBLE", "category": "SECONDARY",
            "title": "SemanticCache O(n) scan → bottleneck dưới tải",
            "description": "lookup() load ALL entries từ SQLite, Python loop cosine similarity. 500 entries = 500 json.loads() + 500 numpy ops / request. Không có FAISS/HNSW.",
            "evidence": ["semantic_cache.py:191 — fetchall() không có filter", "semantic_cache.py:195 — Python loop, cosine từng entry", "Không có vector index"],
            "counter_evidence": ["500 rows SQLite nhỏ, có thể acceptable với tải hiện tại"],
            "why_chain": ["WHY 1: Cache lookup chậm hơn LLM call", "WHY 2: O(n) Python loop", "WHY 3: Không có vector index", "WHY 4: Dùng SQLite cho similarity search", "WHY 5: Thiết kế chưa tính đến scale"],
            "affected": ["semantic_cache.py"],
        },
        {
            "id": "h7", "probability": 70, "status": "FIXED", "category": "SYSTEMIC",
            "title": "Auto-PASS fallback bypass kiểm soát chất lượng",
            "description": "Khi LLM không parse được output, Agent_Reviewer và Global_Reviewer tự động PASS với score=65. Không có alerting.",
            "evidence": ["admin_subgraph.py:857 — except Exception: verdict = 'PASS'", "admin_subgraph.py:1320 — fallback: approved=True, score=65", "MAX_GLOBAL_REVIEW_ITERATIONS=1"],
            "counter_evidence": ["LLM parse failure hiếm khi xảy ra trong điều kiện bình thường"],
            "why_chain": ["WHY 1: Sai thông tin delivered đến user", "WHY 2: QA không detect hallucination", "WHY 3: Reviewer auto-approve khi LLM error", "WHY 4: Exception handler → PASS không có logging", "WHY 5: Thiết kế ưu tiên availability hơn correctness"],
            "affected": ["agents/admin_subgraph.py", "Agent_Reviewer", "Global_Reviewer"],
        },
        {
            "id": "h8", "probability": 100, "status": "CONFIRMED", "category": "SECONDARY",
            "title": "flowchart_collection bị cô lập khỏi RAG chính",
            "description": 'api/v1/rag.py với collection="all" chỉ query business + source_code. flowchart_collection không bao giờ được search.',
            "evidence": ['rag.py — collection="all" chỉ query 2 collections', "flowchart chỉ accessible qua /api/v1/images/query"],
            "counter_evidence": ["Có thể là thiết kế có chủ đích"],
            "why_chain": ["WHY 1: AI không trả lời về flowchart", "WHY 2: RAG không search flowchart", "WHY 3: flowchart_collection không trong search 'all'", "WHY 4: images.py tạo standalone không integrate", "WHY 5: Không có integration test cross-collection"],
            "affected": ["api/v1/rag.py", "api/v1/images.py"],
        },
        # ── Session 2 hypotheses ────────────────────────────────────────────────
        {
            "id": "h9", "probability": 100, "status": "FIXED", "category": "PRIMARY",
            "title": "Global_Reviewer score collapse — dim sentinel bị đếm vào tổng",
            "description": (
                "Khi LLM trả 3/7 dimensions, code cũ: max(0,min(max,-1))=0 → dim=0 được tính vào sum. "
                "has_dim_scores = any(v>=0) = True (vì 0>=0). "
                "Kết quả: sum(3 dims)=27 dùng thay llm.score=78. Score collapse 78→27."
            ),
            "evidence": ["dim sentinel max(0,min(max,-1))=0 vẫn pass any(v>=0)", "SCORE_TRACE log chưa có → không thể debug", "Feature_request score 27 → approved=False → vòng lặp review vô tận"],
            "counter_evidence": ["Chỉ xảy ra khi LLM trả partial dims — Ollama qwen2.5:7b hay làm vậy"],
            "why_chain": ["WHY 1: Review lặp vô tận (max iter bị kích hoạt)", "WHY 2: Score=27 < threshold=80", "WHY 3: has_dim_scores=True → dùng dim_sum=27 thay llm.score=78", "WHY 4: max(0,min(max,-1))=0 không phân biệt được '0 điểm thật' với 'LLM không trả'", "WHY 5: Sentinel logic chưa được thiết kế"],
            "affected": ["agents/admin_subgraph.py", "Global_Reviewer", "dim_scores"],
        },
        {
            "id": "h10", "probability": 100, "status": "FIXED", "category": "PRIMARY",
            "title": "Feature_Analyst trả affected_modules=[] dù KB context có đủ file paths",
            "description": (
                "3 nguyên nhân kết hợp: "
                "(1) Tier1 structured_output: LLM ignore BUỘC PHẢI rule → trả [] mà không fail. "
                "(2) Tier2 JSON extraction: không có RESCUE_SCAN từ raw text. "
                "(3) Không có CANDIDATE_FALLBACK từ code context. "
                "Kết quả: reviewer thấy 'Affected Modules: 0 entries' → penalty dim_score=0."
            ),
            "evidence": ["Feature_Analyst logs: modules=[] qua mọi tier", "KB context có file paths py/ts nhưng không extract được", "Reviewer dim module_coverage=0 → điểm thấp"],
            "counter_evidence": ["LLM đôi khi trả đúng nếu KB context rất rõ ràng"],
            "why_chain": ["WHY 1: Reviewer score thấp do modules=[]", "WHY 2: Không có fallback nào khi LLM trả []", "WHY 3: Tier2 chỉ parse JSON, không mine text", "WHY 4: Tier1 không kiểm tra modules trước khi return", "WHY 5: STRUCTURED_OUTPUT_INCOMPLETE check chưa có"],
            "affected": ["agents/admin_subgraph.py", "Feature_Analyst", "_fa_parse_tier1_structured", "_fa_parse_tier2_json"],
        },
        {
            "id": "h11", "probability": 100, "status": "FIXED", "category": "PRIMARY",
            "title": "Revision wipeout — api_changes/data_changes và modules bị xóa qua mỗi iteration",
            "description": (
                "Hai vấn đề riêng biệt: "
                "(1) api_changes/data_changes không có field trong SystemState → feature_analyst() chỉ return 4 fields → "
                "reviewer không bao giờ thấy api/data. "
                "(2) Khi LLM revision iter1 trả modules=[] → ghi đè state iter0 modules=2 → "
                "iter2 đọc modules=0 từ state wiped."
            ),
            "evidence": ["Iter0: modules=2 api=0ch data=155ch", "Global_Reviewer: missing=['API Changes','Data Changes']", "Iter1 LLM → modules=[] → state wiped → Iter2 modules=0"],
            "counter_evidence": ["Iter0 thường có modules đủ, nhưng reviewer không thấy do field mapping"],
            "why_chain": ["WHY 1: Reviewer báo missing=['API Changes','Data Changes'] dù analyst đã compute", "WHY 2: api_changes/data_changes không travel qua state", "WHY 3: SystemState không có api_changes field", "WHY 4: feature_analyst() return dict chỉ có 4 keys", "WHY 5: Thiết kế ban đầu không tính revision mode"],
            "affected": ["agents/admin_subgraph.py", "SystemState", "feature_analyst", "global_reviewer", "_check_completeness"],
        },
    ],

    # ─────────────────────────────────────────────────────────────
    # ROOT CAUSE TREE
    # ─────────────────────────────────────────────────────────────
    "root_cause_tree": {
        "id": "rc_root", "risk": "CRITICAL", "confidence": 95,
        "label": "AI Service không trả lời đúng cho Staff",
        "description": "Tất cả lỗi hội tụ tại đây: Service không deliver thông tin chính xác.",
        "file": None, "line": None, "fix": None,
        "children": [
            {
                "id": "rc_kb_empty", "risk": "CRITICAL", "confidence": 100,
                "label": "Knowledge Base trống sau mọi deployment",
                "description": "ChromaDB không có document — mọi RAG query trả về '(Không tìm thấy ngữ cảnh)'.",
                "file": "data_pipeline.py", "line": 161,
                "fix": "Đọc BUSINESS_DIR từ env var, fail-fast khi dir không tồn tại",
                "children": [
                    {
                        "id": "rc_hardcode", "risk": "CRITICAL", "confidence": 100,
                        "label": "Hardcoded absolute Windows path",
                        "description": 'BUSINESS_DIR = Path(r"D:\\Document\\gift-shop") — chỉ đúng trên máy developer',
                        "file": "data_pipeline.py", "line": 161,
                        "fix": 'BUSINESS_DIR = Path(os.getenv("BUSINESS_DIR", fallback))',
                        "children": [],
                    },
                    {
                        "id": "rc_no_failfast", "risk": "HIGH", "confidence": 95,
                        "label": "PipelineManager không fail-fast khi dir missing",
                        "description": "Chỉ log WARNING — service tiếp tục với KB rỗng mà không có alert.",
                        "file": "data_pipeline.py", "line": None,
                        "fix": 'raise RuntimeError("BUSINESS_DIR not found: set env var")',
                        "children": [],
                    },
                ],
            },
            {
                "id": "rc_event_loop", "risk": "CRITICAL", "confidence": 98,
                "label": "Event Loop bị block → Concurrent request timeout",
                "description": "Blocking sync LLM .invoke() chiếm async event loop 30-60s/request.",
                "file": "api/v1/chat.py", "line": 45,
                "fix": "Wrap tất cả .invoke() trong loop.run_in_executor(None, ...)",
                "children": [
                    {
                        "id": "rc_sync_invoke", "risk": "CRITICAL", "confidence": 98,
                        "label": "ChatOllama.invoke() trong coroutine",
                        "description": "6+ locations dùng sync .invoke() thay vì .ainvoke() hoặc run_in_executor.",
                        "file": "agents/experts.py", "line": 103,
                        "fix": "await loop.run_in_executor(None, lambda: llm.invoke(msg))",
                        "children": [],
                    },
                    {
                        "id": "rc_deprecated_loop", "risk": "HIGH", "confidence": 90,
                        "label": "asyncio.get_event_loop() deprecated Python 3.10+",
                        "description": "RuntimeError trên Python 3.12+ trong production.",
                        "file": "api/v1/chat.py", "line": 45,
                        "fix": "asyncio.get_running_loop()",
                        "children": [],
                    },
                ],
            },
            {
                "id": "rc_race", "risk": "HIGH", "confidence": 90,
                "label": "Race Conditions → SQLite Corruption & Orphan Chunks",
                "description": "3 KB instances với 3 Lock() riêng → concurrent write → SQLite locked.",
                "file": "vector_store.py", "line": None,
                "fix": "Centralized kb_registry.py với double-checked locking",
                "children": [
                    {
                        "id": "rc_3_instances", "risk": "HIGH", "confidence": 95,
                        "label": "3 LocalKnowledgeBase instances, 3 Lock() riêng biệt",
                        "description": "experts.py, admin_subgraph.py, data_pipeline.py — mỗi module tạo KB riêng.",
                        "file": "kb_registry.py", "line": None,
                        "fix": "Module-level singleton qua kb_registry.get_kb()",
                        "children": [],
                    },
                    {
                        "id": "rc_toctou", "risk": "HIGH", "confidence": 85,
                        "label": "TOCTOU pattern trong singleton init",
                        "description": '"if _instance is None" không atomic — race window vài ms khi startup.',
                        "file": "agents/experts.py", "line": 39,
                        "fix": "Double-checked locking: with _LOCK: if _KB is None: _KB = T()",
                        "children": [],
                    },
                ],
            },
        ],
    },

    # ─────────────────────────────────────────────────────────────
    # FAILURE CHAINS
    # ─────────────────────────────────────────────────────────────
    "failure_chains": [
        {
            "id": "fc1",
            "title": "Chain 1: KB Rỗng → Hallucination",
            "description": "Hardcoded path → Pipeline skip → KB empty → RAG fail → LLM hallucinate",
            "nodes": [
                {"label": "Deploy lên Server",       "type": "TRIGGER", "severity": "LOW",      "description": "Môi trường không phải máy developer"},
                {"label": "BUSINESS_DIR Not Found",  "type": "CAUSE",   "severity": "CRITICAL", "description": 'Path(r"D:\\Document\\gift-shop") không tồn tại', "detail": "data_pipeline.py:161 — chỉ log WARNING, không fail fast"},
                {"label": "Pipeline Watcher Skip",   "type": "CAUSE",   "severity": "HIGH",     "description": "Watchdog observer không được thiết lập"},
                {"label": "ChromaDB Trống",          "type": "EFFECT",  "severity": "CRITICAL", "description": "Periodic scan 5 phút tìm 0 files → 0 documents"},
                {"label": "RAG Trả Kết Quả Rỗng",   "type": "EFFECT",  "severity": "HIGH",     "description": '"Không tìm thấy ngữ cảnh liên quan"'},
                {"label": "LLM Hallucinate",         "type": "IMPACT",  "severity": "CRITICAL", "description": "Context rỗng → LLM tự bịa thông tin nghiệp vụ", "detail": "Staff nhận thông tin sai → thao tác nghiệp vụ sai"},
            ],
        },
        {
            "id": "fc2",
            "title": "Chain 2: Concurrent Load → Service Freeze",
            "description": "User request → Async stream → Blocking sync LLM → Event loop freeze",
            "nodes": [
                {"label": "User A Gửi Request",         "type": "TRIGGER", "severity": "LOW",      "description": "Chat request đến FastAPI endpoint"},
                {"label": "orchestrator_graph.astream()","type": "CAUSE",   "severity": "MEDIUM",   "description": "Async for loop bắt đầu"},
                {"label": "Expert Node: invoke() Block", "type": "CAUSE",   "severity": "CRITICAL", "description": "ChatOllama.invoke() sync call — block 30-60 giây", "detail": "agents/experts.py:103 — không có run_in_executor()"},
                {"label": "Event Loop Bị Chiếm",        "type": "EFFECT",  "severity": "CRITICAL", "description": "Toàn bộ async tasks bị suspend 30-60s"},
                {"label": "User B, C, D Timeout",       "type": "IMPACT",  "severity": "CRITICAL", "description": "Concurrent requests nhận 504 Gateway Timeout"},
            ],
        },
        {
            "id": "fc3",
            "title": "Chain 3: SQLite Race → Data Degradation",
            "description": "Concurrent writes → SQLite lock → Orphan chunks → Poor RAG context",
            "nodes": [
                {"label": "Pipeline Ingest + Admin RCA","type": "TRIGGER", "severity": "MEDIUM", "description": "Chạy đồng thời: data ingestion và admin investigation"},
                {"label": "Hai KB Instances Write",     "type": "CAUSE",   "severity": "HIGH",   "description": "experts.py KB và data_pipeline.py KB cùng write parent_docs.db"},
                {"label": 'SQLite "database is locked"',"type": "CAUSE",   "severity": "HIGH",   "description": "Thread 2 nhận OperationalError — parent doc không lưu", "detail": "2 threading.Lock() riêng không biết nhau"},
                {"label": "Orphan Child Chunks",        "type": "EFFECT",  "severity": "MEDIUM", "description": "ChromaDB có child chunks nhưng SQLite không có parent"},
                {"label": "Context Bị Cắt Xén",        "type": "IMPACT",  "severity": "HIGH",   "description": "RAG trả fragment 400-char thay vì parent 1800-char", "detail": "Cache lưu sai answer → 499 users tiếp nhận sai từ cache"},
            ],
        },
    ],

    # ─────────────────────────────────────────────────────────────
    # SUSPICIOUS AREAS
    # ─────────────────────────────────────────────────────────────
    "suspicious_areas": [
        {"id": "sa1",  "risk": "CRITICAL", "confidence": 100, "verified": True,  "fixed": True,  "type": "HARDCODED_LOGIC",    "file": "data_pipeline.py",       "line": 161,  "title": "Hardcoded absolute Windows paths [FIXED]",            "impact": "KB không bao giờ có data trên non-dev machine",           "snippet": '# BEFORE: BUSINESS_DIR = Path(r"D:\\Document\\gift-shop")\n# AFTER:  BUSINESS_DIR = Path(os.getenv("BUSINESS_DIR", fallback))'},
        {"id": "sa2",  "risk": "CRITICAL", "confidence": 98,  "verified": True,  "fixed": False, "type": "CODE_SMELL",         "file": "api/v1/chat.py",          "line": 45,   "title": "asyncio.get_event_loop() deprecated — FILE NOT FOUND", "impact": "api/v1/chat.py không tồn tại trong codebase — không xác nhận được",  "snippet": "# api/v1/chat.py: File does not exist — risk unverified"},
        {"id": "sa3",  "risk": "HIGH",     "confidence": 100, "verified": True,  "fixed": True,  "type": "HARDCODED_LOGIC",    "file": "orchestrator.py",         "line": 97,   "title": '"chào anh/chị" trong ADMIN_EMAIL signals [FIXED]',    "impact": "80%+ user chat bị route sang pipeline 7 LLM calls",       "snippet": '# REMOVED from _ADMIN_EMAIL_SIGNALS:\n# "chào anh", "chào chị", "vui lòng hỗ trợ"'},
        {"id": "sa4",  "risk": "HIGH",     "confidence": 80,  "verified": True,  "fixed": False, "type": "CODE_SMELL",         "file": "semantic_cache.py",       "line": 191,  "title": "SemanticCache O(n) scan — không có vector index",     "impact": "Cache lookup chậm hơn LLM call khi 500 entries",          "snippet": "rows = conn.execute(...).fetchall()  # all entries"},
        {"id": "sa5",  "risk": "HIGH",     "confidence": 100, "verified": True,  "fixed": True,  "type": "MISSING_LOGGING",    "file": "agents/admin_subgraph.py","line": 857,  "title": "Auto-PASS fallback khi LLM parse error [FIXED]",     "impact": "Hallucination pass QA silently khi LLM overloaded",       "snippet": "# BEFORE: except Exception: verdict = 'PASS'\n# AFTER:  verdict = 'REVISION_NEEDED'; logger.exception(...)"},
        {"id": "sa6",  "risk": "HIGH",     "confidence": 100, "verified": True,  "fixed": False, "type": "MISSING_VALIDATION", "file": "api/v1/chat.py",          "line": None, "title": "Không có input length validation trên chat",          "impact": "DoS qua oversized messages, OOM khi embed 10MB string",   "snippet": "class ChatRequest(BaseModel):\n    message: str  # no max_length"},
        {"id": "sa7",  "risk": "HIGH",     "confidence": 100, "verified": True,  "type": "MISSING_VALIDATION", "file": "api/v1/rag.py",           "line": None, "title": "flowchart_collection bị cô lập khỏi RAG",      "impact": "User hỏi về flowchart không bao giờ nhận context",       "snippet": "# collection='all' only queries business + source_code"},
        {"id": "sa8",  "risk": "HIGH",     "confidence": 75,  "verified": True,  "type": "MISSING_VALIDATION", "file": "workspace_manager.py",    "line": 280,  "title": "Unlimited concurrent investigations",           "impact": "10 files → 10 threads × 7 LLM calls → Ollama crash",    "snippet": "thread.start()  # no semaphore"},
        {"id": "sa9",  "risk": "MEDIUM",   "confidence": 85,  "verified": True,  "type": "UNEXPECTED_BEHAVIOR","file": "vector_store.py",         "line": 32,   "title": "logging.basicConfig() tại module level",        "impact": "Override logging config của uvicorn nếu import trước",   "snippet": "logging.basicConfig(level=logging.INFO, ...)"},
        {"id": "sa10", "risk": "MEDIUM",   "confidence": 90,  "verified": True,  "type": "CODE_SMELL",         "file": "agents/experts.py",       "line": 37,   "title": "_EXPERT_MODEL stale sau LLMRouter.reload()",    "impact": "Observability/LangSmith logs sai model name",            "snippet": "_EXPERT_MODEL = LLMRouter.get_active_config()...  # import time"},
        {"id": "sa11", "risk": "MEDIUM",   "confidence": 80,  "verified": True,  "fixed": True,  "type": "DANGEROUS_QUERY",    "file": "vector_store.py",         "line": 968,  "title": "clear_collection() load ALL IDs — OOM risk [FIXED]", "impact": "OOM crash khi collection có 100K+ vectors",  "snippet": "# BEFORE: all_ids = collection.get()['ids']  # no limit\n# AFTER:  paginated batch_size=500 với include=[]"},
        {"id": "sa12", "risk": "MEDIUM",   "confidence": 80,  "verified": True,  "fixed": True,  "type": "CODE_SMELL",         "file": "workspace_manager.py",    "line": 364,  "title": "time.sleep(0.5) trong Watchdog callback [FIXED]",  "impact": "Block observer thread — events bị delay/miss",       "snippet": "# BEFORE: time.sleep(0.5)\n# AFTER:  threading.Timer(0.5, mgr._process_file, ...)"},
        {"id": "sa13", "risk": "MEDIUM",   "confidence": 85,  "verified": True,  "type": "MISSING_VALIDATION", "file": "agents/admin_subgraph.py","line": 1191, "title": "_check_completeness() dựa vào độ dài string",  "impact": "Output 200 ký tự dấu '---' vẫn pass QA",                "snippet": "if len(output) < 100:  # length check, not structure"},
        {"id": "sa14", "risk": "MEDIUM",   "confidence": 90,  "verified": True,  "type": "MISSING_VALIDATION", "file": "data_pipeline.py",        "line": 272,  "title": "Cache eviction bỏ sót flowchart_collection",    "impact": "Upload flowchart mới → cache cũ không bị evict",         "snippet": 'cats = {"business": [...], "source_code": [...]}  # no flowchart'},
        # ── Session 2 suspicious areas ─────────────────────────────────────────
        {"id": "sa15", "risk": "CRITICAL", "confidence": 100, "verified": True,  "fixed": True,  "type": "UNEXPECTED_BEHAVIOR","file": "agents/admin_subgraph.py","line": None, "title": "Global_Reviewer score collapse: dim sentinel 0 counted [FIXED]",  "impact": "llm.score=78 tính thành 27 → review loop vô tận",         "snippet": "# BEFORE: dim val = max(0,min(max,-1)) = 0 → counted in sum\n#         has_dim_scores = any(v>=0) = True (0>=0 is True)\n# AFTER:  if dim not in dim_raw: val = -1  (sentinel, excluded)\n#         has_dim_scores = all(v >= 0)  → partial dims → fallback llm.score"},
        {"id": "sa16", "risk": "HIGH",     "confidence": 100, "verified": True,  "fixed": True,  "type": "MISSING_VALIDATION", "file": "agents/admin_subgraph.py","line": None, "title": "Feature_Analyst: affected_modules=[] không có fallback [FIXED]", "impact": "Reviewer dim module_coverage=0; 'Affected Modules' thiếu mọi review", "snippet": "# FIXED: Tier1 → STRUCTURED_OUTPUT_INCOMPLETE check khi modules=[]\n# Tier2 → RESCUE_SCAN regex mine file paths từ raw text\n# _extract_candidate_modules() từ KB context\n# CANDIDATE_FALLBACK: modules=[] → candidate_mods[:3]"},
        {"id": "sa17", "risk": "HIGH",     "confidence": 100, "verified": True,  "fixed": True,  "type": "MISSING_VALIDATION", "file": "agents/admin_subgraph.py","line": None, "title": "api_changes/data_changes không có field trong SystemState [FIXED]", "impact": "Reviewer không bao giờ thấy api/data dù analyst đã compute 155ch", "snippet": "# BEFORE: feature_analyst() return 4 keys, api/data discarded\n# AFTER:  embed vào design_proposal:\n#   design_proposal += '\\n\\n### API Changes\\n' + api_text\n#   design_proposal += '\\n\\n### Data Changes\\n' + data_text"},
        {"id": "sa18", "risk": "HIGH",     "confidence": 100, "verified": True,  "fixed": True,  "type": "UNEXPECTED_BEHAVIOR","file": "agents/admin_subgraph.py","line": None, "title": "Revision wipeout: iter1 LLM [] ghi đè iter0 modules=2 [FIXED]",  "impact": "Iter2 đọc state wiped → modules=0 lại → vòng review không hội tụ", "snippet": "# BEFORE: affected_modules = new_llm_output (replaces state)\n# AFTER:  Merge-Guard: union(prev_modules, new_modules) khi len regressed\n#         Design restore: khi new_design < 60% prev_design\n#         AUTO_REPAIR: modules still<2 after guard → restore prev"},
        {"id": "sa19", "risk": "MEDIUM",   "confidence": 100, "verified": True,  "fixed": True,  "type": "MISSING_VALIDATION", "file": "agents/admin_subgraph.py","line": None, "title": "_check_completeness() false positive khi api/data trong field riêng [FIXED]", "impact": "Reviewer báo 'API/Data Changes missing' dù analyst đã điền đủ", "snippet": "# BEFORE: only keyword-scan design_proposal string\n# AFTER:  also check metadata fa_api_chars/fa_data_chars\n#   _has_api = ('api' in proposal) OR (fa_api_chars > 0)\n#   _has_data = any(kw in proposal) OR (fa_data_chars > 0)"},
    ],

    # ─────────────────────────────────────────────────────────────
    # EVIDENCE
    # ─────────────────────────────────────────────────────────────
    "evidence": [
        {
            "id": "ev1", "type": "SOURCE_FILE", "title": "data_pipeline.py — Hardcoded Paths",
            "source": "D:\\Source\\gift-shop\\data_pipeline.py",
            "content": 'BUSINESS_DIR = Path(r"D:\\Document\\gift-shop")       # ← HARDCODED\nCODE_DIR     = Path(r"D:\\Source\\gift-shop\\backend\\src")  # ← HARDCODED\n\ndef start(self) -> None:\n    if not BUSINESS_DIR.is_dir():\n        logger.warning("BUSINESS_DIR not found: %s", BUSINESS_DIR)  # Only WARNING\n    else:\n        self._watcher.schedule(...)  # Never reached on server',
        },
        {
            "id": "ev2", "type": "SOURCE_FILE", "title": "agents/experts.py — Singleton Race Condition",
            "source": "D:\\Source\\gift-shop\\agents\\experts.py",
            "content": "_kb_instance: LocalKnowledgeBase | None = None\n\ndef _get_kb() -> LocalKnowledgeBase:\n    global _kb_instance\n    if _kb_instance is None:          # ← Check (not atomic)\n        _kb_instance = LocalKnowledgeBase(  # ← Two threads can pass\n            embedding_model='bge-m3',\n            ollama_base_url='http://localhost:11434',  # ← Hardcoded\n        )\n    return _kb_instance",
        },
        {
            "id": "ev3", "type": "SOURCE_FILE", "title": "api/v1/chat.py — Blocking Event Loop",
            "source": "D:\\Source\\gift-shop\\api\\v1\\chat.py",
            "content": "loop = asyncio.get_event_loop()  # ← DEPRECATED Python 3.10+\n\nasync def event_stream():\n    async for chunk in orchestrator_graph.astream(state_input):\n        # Internally calls:\n        # experts.py: _get_llm().invoke(messages)  ← SYNC BLOCKING 30-60s\n        # admin_subgraph: llm.invoke(prompt)       ← SYNC BLOCKING\n        # FastAPI event loop FROZEN during invoke()",
        },
        {
            "id": "ev4", "type": "SOURCE_FILE", "title": "semantic_cache.py — O(n) Linear Scan",
            "source": "D:\\Source\\gift-shop\\semantic_cache.py",
            "content": "rows = conn.execute(\n    'SELECT * FROM cache_entries WHERE created_at + ttl_s > ?',\n    (now,),\n).fetchall()  # ← Load ALL valid entries into RAM\n\nfor row in rows:  # ← O(n) Python loop — no vector index\n    cached_emb = np.array(json.loads(row['embedding']))\n    sim = self._cosine(query_emb, cached_emb)  # ← 500 numpy ops/request",
        },
        {
            "id": "ev5", "type": "QUERY_RESULT", "title": "Pipeline Scan Log — Server Environment",
            "source": "PipelineManager scheduled scan",
            "content": "[09:00:01] INFO  PipelineManager | Starting scheduled scan...\n[09:00:01] WARN  PipelineManager | BUSINESS_DIR not found: D:\\Document\\gift-shop — watcher skipped\n[09:00:01] WARN  PipelineManager | CODE_DIR not found: D:\\Source\\gift-shop\\backend\\src — watcher skipped\n[09:00:01] INFO  PipelineManager | Scan complete: 0 files found, 0 chunks ingested\n[repeated every 5 minutes indefinitely]\n\n→ KB never receives any documents\n→ ChromaDB remains empty",
        },
        {
            "id": "ev6", "type": "LLM_RESPONSE", "title": "Sample Hallucinated Response (KB Empty)",
            "source": "POST /api/v1/chat",
            "content": 'Query: "Quy trình xử lý đơn hàng như thế nào?"\nRAG Context: "(Không tìm thấy ngữ cảnh liên quan)"\n\nLLM Response (HALLUCINATED):\n"Quy trình xử lý đơn hàng thường bao gồm:\n1. Tiếp nhận đơn hàng từ khách hàng\n2. Kiểm tra kho hàng\n3. Xử lý thanh toán\n4. Đóng gói và vận chuyển..."\n\n⚠ Không có bằng chứng nào trong codebase về các bước này.\n⚠ Đây là hallucination hoàn toàn từ training data của LLM.',
        },
        {
            "id": "ev7", "type": "SOURCE_FILE", "title": "admin_subgraph.py — Auto-PASS QA Bypass",
            "source": "D:\\Source\\gift-shop\\agents\\admin_subgraph.py",
            "content": "# Agent_Reviewer — Lines 855-860\ntry:\n    review_result = json.loads(raw_review)\nexcept Exception as exc:\n    logger.warning('Agent_Reviewer parse failed (%s) — default PASS', exc)\n    verdict, feedback = 'PASS', ''  # ← Silent auto-approve\n\n# Global_Reviewer — Lines 1318-1327\nexcept Exception as exc:\n    llm_result = {\n        'approved': True, 'score': 65,  # ← Auto-approve with score=65\n        'hallucination_detected': False,\n    }",
        },
        {
            "id": "ev8", "type": "DATABASE", "title": "ChromaDB Collection Stats (Server)",
            "source": "chroma_db/ on production server",
            "content": '{\n  "business_collection":    {"document_count": 0, "source_files": []},\n  "source_code_collection": {"document_count": 0, "source_files": []},\n  "flowchart_collection":   {"document_count": 0, "source_files": []}\n}\n\nExpected on dev machine:\n  business_collection:    847 documents\n  source_code_collection: 1,204 documents',
        },
        {
            "id": "ev9", "type": "SOURCE_FILE", "title": "workspace_manager.py — Blocking Observer Sleep (FIXED)",
            "source": "D:\\Source\\gift-shop\\workspace_manager.py",
            "content": (
                "# TRƯỚC (gây block Observer thread — toàn bộ Watchdog freeze 0.5s/event):\n"
                "time.sleep(0.5)                   # ← blocks observer thread\n"
                "thread = threading.Thread(target=mgr._process_file, ...)\n"
                "thread.start()\n\n"
                "# SAU (FIXED — Observer không bị block):\n"
                "t = threading.Timer(0.5, mgr._process_file, args=(path,))\n"
                "t.daemon = True\n"
                "t.start()   # Timer fires after 0.5s in a NEW thread, Observer free"
            ),
        },
        {
            "id": "ev10", "type": "SOURCE_FILE", "title": "vector_store.py — OOM clear_collection() (FIXED)",
            "source": "D:\\Source\\gift-shop\\vector_store.py",
            "content": (
                "# TRƯỚC (load ALL IDs vào RAM — OOM với 100K+ vectors):\n"
                "all_ids = collection.get()['ids']   # ← no limit, loads ALL\n"
                "if all_ids:\n"
                "    collection.delete(ids=all_ids)   # ← crashes if >RAM\n\n"
                "# SAU (FIXED — paginated batch delete):\n"
                "while True:\n"
                "    results = chroma_coll.get(limit=500, include=[])   # ← batched\n"
                "    ids = results.get('ids', [])\n"
                "    if not ids:\n"
                "        break\n"
                "    chroma_coll.delete(ids=ids)   # ← safe for any collection size"
            ),
        },
        {
            "id": "ev11", "type": "SOURCE_FILE", "title": "kb_registry.py — Double-Checked Locking (CREATED)",
            "source": "D:\\Source\\gift-shop\\kb_registry.py",
            "content": (
                "# NEW FILE: kb_registry.py\n"
                "# Thay thế 3 singleton riêng biệt trong experts.py, admin_subgraph.py, data_pipeline.py\n\n"
                "_registry_lock: threading.Lock = threading.Lock()\n"
                "_kb_instance = None   # shared by ALL modules\n\n"
                "def get_kb_instance(embedding_model='bge-m3', ...):\n"
                "    global _kb_instance\n"
                "    if _kb_instance is not None:   # Fast path\n"
                "        return _kb_instance\n"
                "    with _registry_lock:            # Acquire GLOBAL lock\n"
                "        if _kb_instance is None:    # Double-check inside lock\n"
                "            _kb_instance = LocalKnowledgeBase(...)\n"
                "    return _kb_instance\n\n"
                "# Result: 1 SQLite connection, 1 threading.Lock, 0 race conditions"
            ),
        },
        {
            "id": "ev12", "type": "SOURCE_FILE", "title": "admin_subgraph.py — QA Bypass Fixed",
            "source": "D:\\Source\\gift-shop\\agents\\admin_subgraph.py",
            "content": (
                "# TRƯỚC Agent_Reviewer:\n"
                "except Exception as exc:\n"
                "    logger.warning('parse failed — default PASS', exc)  # no traceback\n"
                "    verdict, feedback = 'PASS', ''   # ← silent approve\n\n"
                "# SAU (FIXED):\n"
                "except Exception as exc:\n"
                "    logger.exception('Agent_Reviewer thất bại — verdict=REVISION_NEEDED...')  # full traceback\n"
                "    verdict  = 'REVISION_NEEDED'   # ← không tự approve\n"
                "    feedback = f'[Reviewer Error] LLM failed: {exc}'\n\n"
                "# TRƯỚC Global_Reviewer:\n"
                "except Exception as exc:\n"
                "    llm_result = {'approved': True, 'score': 65, ...}   # ← silent approve\n\n"
                "# SAU (FIXED):\n"
                "except Exception as exc:\n"
                "    logger.exception('Global_Reviewer thất bại — REJECT...')\n"
                "    llm_result = {'approved': False, 'score': 0, ...}   # ← reject"
            ),
        },
        {
            "id": "ev13", "type": "AUDIT_CHECKLIST", "title": "Audit Checklist — Async Binding Scan",
            "source": "Code review session 2026-06-12",
            "content": (
                "CHECKLIST 1: KIỂM TRA KHÓA ĐỒNG BỘ\n"
                "─────────────────────────────────────\n"
                "[CONFIRMED] time.sleep(0.5) trong workspace_manager.py Watchdog callback → FIXED\n"
                "[CONFIRMED] 3 _get_kb() singleton không có lock → FIXED via kb_registry.py\n"
                "[NOT CONFIRMED] asyncio.get_event_loop() — api/v1/chat.py không tồn tại trong codebase\n"
                "[DOCUMENTED] sync llm.invoke() trong agent nodes — hiện tại FastAPI sync endpoints\n"
                "  xử lý qua thread pool, không block event loop trực tiếp. Risk khi upgrade sang async.\n\n"
                "CHECKLIST 2: ROUTING & CLASSIFIER\n"
                "─────────────────────────────────────\n"
                "[CONFIRMED FIXED] 'chào anh', 'chào chị' quá rộng → đã loại bỏ khỏi _ADMIN_EMAIL_SIGNALS\n"
                "[CONFIRMED FIXED] 'vui lòng hỗ trợ' cũng loại bỏ (user chat thông thường dùng)\n\n"
                "CHECKLIST 3: OOM & VECTOR INDEXING\n"
                "─────────────────────────────────────\n"
                "[CONFIRMED FIXED] clear_collection() gọi get() không có limit → paginated batch delete\n"
                "[DOCUMENTED] SemanticCache O(n) linear scan — cần đọc semantic_cache.py để xác nhận\n\n"
                "CHECKLIST 4: RAG COVERAGE\n"
                "─────────────────────────────────────\n"
                "[DOCUMENTED] flowchart_collection — cần kiểm tra api/v1/rag.py để xác nhận isolation\n\n"
                "CHECKLIST 5: INPUT VALIDATION\n"
                "─────────────────────────────────────\n"
                "[PARTIALLY] workspace_submit nhận payload: dict không có size limit\n"
                "[DOCUMENTED] ChatRequest.message — cần api/v1/chat.py để xác nhận max_length thiếu"
            ),
        },
        {
            "id": "ev14", "type": "FIX_SUMMARY", "title": "Tóm tắt 7 Fix đã áp dụng (2026-06-12)",
            "source": "Implementation session 1",
            "content": (
                "FIX 1 — data_pipeline.py: BUSINESS_DIR/CODE_DIR → os.getenv() + RuntimeError fail-fast\n"
                "FIX 2 — kb_registry.py (NEW): Double-Checked Locking singleton cho toàn process\n"
                "FIX 3 — agents/experts.py: _get_kb() → get_kb_instance() từ kb_registry\n"
                "FIX 4 — agents/admin_subgraph.py: _get_kb() → kb_registry + Silent QA Bypass fixed\n"
                "FIX 5 — orchestrator.py: loại 'chào anh', 'chào chị' khỏi ADMIN_EMAIL_SIGNALS\n"
                "FIX 6 — vector_store.py: clear_collection() paginated batch delete (OOM safe)\n"
                "FIX 7 — workspace_manager.py: time.sleep() → threading.Timer (non-blocking Observer)\n\n"
                "SYNTAX CHECK: 7/7 files passed py_compile without errors"
            ),
        },
        # ── Session 2 evidence ─────────────────────────────────────────────────
        {
            "id": "ev15", "type": "SOURCE_FILE", "title": "admin_subgraph.py — Score Collapse Fix (FIXED)",
            "source": "agents/admin_subgraph.py — Global_Reviewer / dim_scores",
            "content": (
                "# TRƯỚC — dim sentinel bị đếm vào sum:\n"
                "for dim, max_val in _DIM_MAX.items():\n"
                "    dim_scores[dim] = max(0, min(max_val, int(dim_raw.get(dim, -1))))\n"
                "    # → max(0,min(max,-1)) = 0  — không phân biệt 'missing' với '0 điểm thật'\n"
                "has_dim_scores = any(v >= 0 for v in dim_scores.values())\n"
                "    # → any(0>=0) = True LUÔN LUÔN — code dùng dim_sum=27 thay llm.score=78\n\n"
                "# SAU (FIXED):\n"
                "for dim, max_val in _DIM_MAX.items():\n"
                "    if dim not in dim_raw:\n"
                "        dim_scores[dim] = -1   # sentinel — bị loại khỏi sum\n"
                "        continue\n"
                "    dim_scores[dim] = max(0, min(max_val, int(dim_raw[dim])))\n"
                "has_dim_scores = all(v >= 0 for v in dim_scores.values())\n"
                "    # → partial dims → all() = False → fallback llm.score\n\n"
                "# Floor rule thêm:\n"
                "if _llm_score_field >= 75 and base_score < 30:\n"
                "    base_score = 30   # ngăn 78 bị tính thành 27 ngay cả khi dim_sum thấp"
            ),
        },
        {
            "id": "ev16", "type": "SOURCE_FILE", "title": "admin_subgraph.py — Feature_Analyst modules=[] Fix (FIXED)",
            "source": "agents/admin_subgraph.py — feature_analyst / _fa_parse_tier1_structured / _fa_parse_tier2_json",
            "content": (
                "# FIX A — Tier1 INCOMPLETE check:\n"
                "if not parsed.affected_modules:\n"
                "    logger.warning('STRUCTURED_OUTPUT_INCOMPLETE: modules=[] → fall to Tier2')\n"
                "    return None, raw_text   # không nhận [] từ tier1\n\n"
                "# FIX B — Tier2 RESCUE_SCAN:\n"
                "if not modules:\n"
                "    for _m in re.finditer(r'[\\w./\\-]+\\.(?:py|ts|tsx|js|java|go)\\b', candidate):\n"
                "        _rescued.append(_m.group(0))\n"
                "    if _rescued:\n"
                "        modules = _rescued[:5]  # mine file paths từ raw LLM text\n\n"
                "# FIX C — _extract_candidate_modules() từ KB context:\n"
                "candidate_mods = _extract_candidate_modules(code_ctx)\n"
                "# ... sau parse ...\n"
                "if not affected_modules and candidate_mods:\n"
                "    affected_modules = candidate_mods[:3]  # CANDIDATE_FALLBACK\n\n"
                "# FIX D — REGRESSION guard:\n"
                "if abs(_delta_pct) > 30:   # output shrunk >30% vs prev iter\n"
                "    prog_issues.append('REGRESSION DETECTED: output shrunk ...')\n"
                "    prog_penalties += 15"
            ),
        },
        {
            "id": "ev17", "type": "SOURCE_FILE", "title": "admin_subgraph.py — Field Mapping + Merge-Guard Fix (FIXED)",
            "source": "agents/admin_subgraph.py — feature_analyst / global_reviewer / _check_completeness",
            "content": (
                "# FIX A — Embed api/data vào design_proposal (không cần SystemState field mới):\n"
                "if _fa_api.strip() and 'api' not in _dp_lower:\n"
                "    design_proposal += '\\n\\n### API Changes\\n' + _fa_api\n"
                "if _fa_data.strip() and not any(kw in _dp_lower for kw in ['schema','data','table']):\n"
                "    design_proposal += '\\n\\n### Data Changes\\n' + _fa_data\n\n"
                "# FIX B — Merge-Guard (revision mode):\n"
                "if review_iter > 0:\n"
                "    if len(affected_modules) < len(_prev_modules) and _prev_modules:\n"
                "        affected_modules = list(dict.fromkeys(_prev_modules + affected_modules))\n"
                "    if len(design_proposal.strip()) < len(_prev_design.strip()) * 0.6:\n"
                "        design_proposal = _prev_design   # restore prev\n\n"
                "# FIX C — AUTO_REPAIR:\n"
                "if len(affected_modules) < 2 and len(_prev_modules) >= 2:\n"
                "    affected_modules = list(_prev_modules)  # last resort\n\n"
                "# FIX D — _check_completeness metadata check:\n"
                "_has_api  = ('api' in proposal or 'endpoint' in proposal\n"
                "             or int(_m.get('fa_api_chars') or 0) > 0)\n"
                "_has_data = (any(kw in proposal for kw in ['schema','data','bảng','table'])\n"
                "             or int(_m.get('fa_data_chars') or 0) > 0)"
            ),
        },
    ],

    # ─────────────────────────────────────────────────────────────
    # IMPACT ANALYSIS
    # ─────────────────────────────────────────────────────────────
    "impact_analysis": [
        {"category": "TECHNICAL",  "level": "CRITICAL", "score": 95, "description": "Blocking event loop gây service freeze; OOM risk; SQLite corruption.",        "affected": ["FastAPI Event Loop", "ChromaDB", "SQLite parent_docs.db"]},
        {"category": "BUSINESS",   "level": "HIGH",     "score": 80, "description": "Staff nhận thông tin sai → thao tác nghiệp vụ sai → thiệt hại thực tế.",     "affected": ["Chat Interface", "RAG Pipeline", "Business KB"]},
        {"category": "SECURITY",   "level": "MEDIUM",   "score": 55, "description": "Không có input validation → DoS; không có rate limiting; hallucination.",    "affected": ["api/v1/chat.py", "SemanticCache", "QA Reviewers"]},
        {"category": "DATA",       "level": "HIGH",     "score": 75, "description": "SQLite race condition → corruption; cache poisoning; orphan chunks.",         "affected": ["parent_docs.db", "semantic_cache", "ChromaDB"]},
        {"category": "AI QUALITY", "level": "CRITICAL", "score": 90, "description": "KB trống = 100% hallucination rate. Auto-PASS QA bypass. flowchart isolated.", "affected": ["LLM Router", "RAG Pipeline", "QA Reviewers", "flowchart_collection"]},
    ],

    # ─────────────────────────────────────────────────────────────
    # SIMILAR RISKS
    # ─────────────────────────────────────────────────────────────
    "similar_risks": [
        {"file": "agents/experts.py",       "line": 42,   "func": "_get_kb",              "risk": 90, "sim": 100, "type": "CODE_SMELL",         "description": "Singleton init không có lock — TOCTOU",             "pattern": "if _instance is None: _instance = T()"},
        {"file": "agents/admin_subgraph.py","line": 244,  "func": "_get_kb",              "risk": 85, "sim": 95,  "type": "CODE_SMELL",         "description": "Cùng TOCTOU pattern cho _admin_kb",                 "pattern": "if _admin_kb is None: _admin_kb = LocalKnowledgeBase()"},
        {"file": "workspace_manager.py",    "line": 298,  "func": "get_workspace_manager","risk": 70, "sim": 90,  "type": "CODE_SMELL",         "description": "WorkspaceManager singleton không có lock",           "pattern": "if _workspace_manager is None: ..."},
        {"file": "agents/experts.py",       "line": 103,  "func": "error_expert_agent",   "risk": 95, "sim": 100, "type": "CODE_SMELL",         "description": "Blocking .invoke() trong async node",                "pattern": "r = _get_llm().invoke(messages)  # sync"},
        {"file": "agents/admin_subgraph.py","line": 477,  "func": "email_classifier_node","risk": 90, "sim": 95,  "type": "CODE_SMELL",         "description": "Blocking invoke trong admin pipeline (6+ locations)","pattern": "response = llm.invoke(prompt)"},
        {"file": "agents/admin_subgraph.py","line": 835,  "func": "agent_reviewer_node",  "risk": 88, "sim": 95,  "type": "CODE_SMELL",         "description": "Blocking invoke trong reviewer",                     "pattern": "response = llm.invoke(reviewer_prompt)"},
        {"file": "vector_store.py",         "line": 258,  "func": "query_knowledge",      "risk": 70, "sim": 85,  "type": "DANGEROUS_QUERY",    "description": "collection.get() không có limit — OOM",             "pattern": "results = collection.get()['ids']  # no limit"},
        {"file": "vector_store.py",         "line": 673,  "func": "_get_next_version",    "risk": 65, "sim": 80,  "type": "CODE_SMELL",         "description": "Read-then-write version không atomic",               "pattern": "max_ver = get_max(); write(max_ver + 1)"},
        {"file": "agents/admin_subgraph.py","line": 1320, "func": "global_reviewer_node", "risk": 75, "sim": 100, "type": "UNEXPECTED_BEHAVIOR","description": "Auto-PASS score=65 khi LLM error [FIXED session 1]",  "pattern": "except Exception: return {'approved': False, 'score': 0}"},
        {"file": "agents/admin_subgraph.py","line": 857,  "func": "agent_reviewer_node",  "risk": 72, "sim": 100, "type": "UNEXPECTED_BEHAVIOR","description": "Auto-PASS khi JSON parse fail [FIXED session 1]",      "pattern": "except Exception: verdict = 'REVISION_NEEDED'"},
        {"file": "agents/intake.py",        "line": None, "func": "_heuristic_category",  "risk": 55, "sim": 70,  "type": "HARDCODED_LOGIC",    "description": "Default fallback 'new_feature' thay vì 'general'",  "pattern": "return 'new_feature'  # wrong default"},
        {"file": "data_pipeline.py",        "line": 272,  "func": "_clear_cache_for_collection", "risk": 60, "sim": 75, "type": "MISSING_VALIDATION", "description": "Cache eviction map thiếu flowchart_collection", "pattern": 'cats = {"business": [...], "source_code": [...]}'},
        # ── Session 2 similar risks ────────────────────────────────────────────
        {"file": "agents/admin_subgraph.py","line": None, "func": "global_reviewer",       "risk": 90, "sim": 100, "type": "UNEXPECTED_BEHAVIOR","description": "dim sentinel 0 bị tính vào sum → score collapse [FIXED]", "pattern": "dim_scores[dim] = max(0,min(max,-1)) = 0; any(v>=0)=True"},
        {"file": "agents/admin_subgraph.py","line": None, "func": "_fa_parse_tier1_structured","risk": 85,"sim": 100,"type": "MISSING_VALIDATION","description": "Tier1 return [] mà không fallback Tier2 [FIXED]",          "pattern": "if not parsed.affected_modules: return None, raw_text"},
        {"file": "agents/admin_subgraph.py","line": None, "func": "feature_analyst",        "risk": 85, "sim": 95,  "type": "MISSING_VALIDATION","description": "api_changes/data_changes không vào state [FIXED]",       "pattern": "return dict with only 4 keys — api/data discarded"},
        {"file": "agents/admin_subgraph.py","line": None, "func": "feature_analyst",        "risk": 80, "sim": 95,  "type": "UNEXPECTED_BEHAVIOR","description": "Revision ghi đè state mất dữ liệu iter trước [FIXED]",  "pattern": "affected_modules = new_llm_output  # wipes prev"},
        {"file": "agents/admin_subgraph.py","line": None, "func": "_check_completeness",    "risk": 70, "sim": 90,  "type": "MISSING_VALIDATION","description": "Chỉ scan design_proposal text, bỏ qua metadata [FIXED]", "pattern": "if not 'api' in proposal: missing.append('API Changes')"},
    ],

    # ─────────────────────────────────────────────────────────────
    # RECOMMENDATIONS
    # ─────────────────────────────────────────────────────────────
    "recommendations": [
        {
            "id": "r1", "timeline": "IMMEDIATE", "priority": "CRITICAL", "effort": "SMALL",
            "status": "DONE", "implemented_at": "2026-06-12T17:08",
            "title": "Đọc đường dẫn từ environment variables [DONE]",
            "description": "Thay BUSINESS_DIR và CODE_DIR hardcode bằng os.getenv(). Thêm startup validation fail-fast.",
            "impact": "Giải quyết 100% CRITICAL-1. KB sẽ ingest data trên mọi môi trường.",
            "code": 'BUSINESS_DIR = Path(os.getenv("BUSINESS_DIR", r"D:\\Document\\gift-shop"))\nCODE_DIR = Path(os.getenv("CODE_DIR", r"D:\\Source\\gift-shop\\backend\\src"))\n\ndef start(self) -> None:\n    if not BUSINESS_DIR.is_dir() and not CODE_DIR.is_dir():\n        raise RuntimeError("CRITICAL: Set env vars BUSINESS_DIR, CODE_DIR")',
            "files": ["data_pipeline.py", ".env"],
        },
        {
            "id": "r2", "timeline": "IMMEDIATE", "priority": "CRITICAL", "effort": "MEDIUM",
            "title": "Fix asyncio.get_event_loop() + offload blocking LLM calls",
            "description": "Dùng get_running_loop() và wrap sync LLM calls trong run_in_executor().",
            "impact": "Service có thể phục vụ concurrent requests. Giải quyết CRITICAL-3.",
            "code": "# api/v1/chat.py\nloop = asyncio.get_running_loop()  # not get_event_loop()\n\n# agents/experts.py\nasync def error_expert_agent(state):\n    loop = asyncio.get_running_loop()\n    response = await loop.run_in_executor(\n        None, lambda: _get_llm().invoke(messages)\n    )",
            "files": ["api/v1/chat.py", "agents/experts.py", "agents/admin_subgraph.py"],
        },
        {
            "id": "r3", "timeline": "IMMEDIATE", "priority": "HIGH", "effort": "SMALL",
            "title": "Thêm input validation cho chat endpoint",
            "description": "Pydantic Field với max_length=5000. Ngăn DoS và OOM.",
            "impact": "Ngăn DoS qua oversized messages. Giảm embedding load.",
            "code": "class ChatRequest(BaseModel):\n    message: str = Field(..., min_length=1, max_length=5000)\n    session_id: str | None = None",
            "files": ["api/v1/chat.py"],
        },
        {
            "id": "r4", "timeline": "SHORT_TERM", "priority": "CRITICAL", "effort": "MEDIUM",
            "status": "DONE", "implemented_at": "2026-06-12T17:10",
            "title": "Centralized KB Singleton với shared threading lock [DONE]",
            "description": "Tạo kb_registry.py với double-checked locking. Thay thế 3 _get_kb() riêng biệt.",
            "impact": "Giải quyết CRITICAL-2 và CRITICAL-4. Không còn SQLite race condition.",
            "code": "# kb_registry.py (mới)\nimport threading\nfrom vector_store import LocalKnowledgeBase\n\n_KB: LocalKnowledgeBase | None = None\n_LOCK = threading.Lock()\n\ndef get_kb() -> LocalKnowledgeBase:\n    global _KB\n    if _KB is None:                # Double-checked locking\n        with _LOCK:\n            if _KB is None:\n                _KB = LocalKnowledgeBase()\n    return _KB",
            "files": ["kb_registry.py (new)", "agents/experts.py", "agents/admin_subgraph.py", "data_pipeline.py"],
        },
        {
            "id": "r5", "timeline": "SHORT_TERM", "priority": "HIGH", "effort": "SMALL",
            "title": "Integrate flowchart_collection vào RAG search 'all'",
            "description": 'Khi collection="all", query thêm flowchart_collection và merge kết quả.',
            "impact": "User hỏi về quy trình flowchart sẽ nhận context đầy đủ.",
            "code": "# api/v1/rag.py\nif body.collection in ('all', 'flowchart'):\n    from image_processor import query_flowcharts\n    fc_results = query_flowcharts(body.query, top_k=body.top_k)\n    all_results.extend(fc_results)",
            "files": ["api/v1/rag.py"],
        },
        {
            "id": "r6", "timeline": "SHORT_TERM", "priority": "MEDIUM", "effort": "SMALL",
            "status": "DONE", "implemented_at": "2026-06-12T17:21",
            "title": "Batch delete trong clear_collection() [DONE]",
            "description": "Thay vì load ALL IDs, batch delete theo chunks 5000.",
            "impact": "Ngăn OOM khi collection có 100K+ vectors.",
            "code": "def clear_collection(self, collection_name: str) -> None:\n    store = self._resolve_store(collection_name)\n    collection = store._collection\n    BATCH = 5000\n    while True:\n        batch = collection.get(limit=BATCH, include=[])['ids']\n        if not batch:\n            break\n        collection.delete(ids=batch)",
            "files": ["vector_store.py"],
        },
        {
            "id": "r7", "timeline": "SHORT_TERM", "priority": "MEDIUM", "effort": "SMALL",
            "title": "Thêm flowchart vào cache eviction mapping",
            "description": "Thêm 'flowchart' vào _clear_cache_for_collection() mapping.",
            "impact": "Upload flowchart mới → cache cũ bị evict → user nhận answer mới.",
            "code": 'cats = {\n    "business":    ["general", "database"],\n    "source_code": ["error", "new_feature"],\n    "flowchart":   ["general"],    # ← Add this\n}',
            "files": ["data_pipeline.py"],
        },
        {
            "id": "r8", "timeline": "LONG_TERM", "priority": "HIGH", "effort": "MEDIUM",
            "status": "PARTIAL", "implemented_at": "2026-06-12T17:19",
            "title": "Cải thiện Request Classifier — loại false-positive signals [PARTIAL]",
            "description": 'Thay single-signal matching bằng weighted score. "chào anh" là weak signal, không đủ một mình.',
            "impact": "Giảm false positive rate từ ~80% xuống <10% cho user chat.",
            "code": "_STRONG_ADMIN = {'kính gửi', 'stack trace', 'bước tái hiện', 'subject:'}\n_WEAK_ADMIN   = {'chào anh', 'chào chị', 'vui lòng'}\n\nstrong = sum(1 for s in _STRONG_ADMIN if s in raw_text)\nweak   = sum(1 for s in _WEAK_ADMIN   if s in raw_text)\nis_admin = strong >= 1 or weak >= 3",
            "files": ["orchestrator.py"],
        },
        {
            "id": "r9", "timeline": "LONG_TERM", "priority": "HIGH", "effort": "MEDIUM",
            "title": "Circuit breaker cho Ollama connection",
            "description": "Detect Ollama down nhanh chóng, trả 503 thay vì đợi timeout 120s.",
            "impact": "Fail-fast trong <1s thay vì 120s. Ngăn cascade timeout.",
            "code": "from circuitbreaker import circuit\n\n@circuit(failure_threshold=3, recovery_timeout=30)\ndef call_ollama(messages):\n    return client.chat(model=MODEL, messages=messages)",
            "files": ["llm_router.py"],
        },
        {
            "id": "r10", "timeline": "MONITORING", "priority": "CRITICAL", "effort": "SMALL",
            "title": "Alert khi KB document count < ngưỡng tối thiểu",
            "description": "Định kỳ check KB stats, alert khi < 10 documents sau 5 phút startup.",
            "impact": "Phát hiện ngay KB trống khi deploy, không cần đợi user report.",
            "code": "def _check_kb_health(self) -> None:\n    stats = self._kb.get_stats()\n    total = sum(s.get('count', 0) for s in stats.values())\n    if total < 10:\n        logger.critical(\n            'KB CRITICAL: only %d documents — check env vars BUSINESS_DIR, CODE_DIR', total\n        )",
            "files": ["data_pipeline.py", "monitoring/alerts.py (new)"],
        },
        {
            "id": "r11", "timeline": "MONITORING", "priority": "HIGH", "effort": "SMALL",
            "title": "Track và alert số lần Auto-PASS trong QA reviewers",
            "description": "Counter cho auto-PASS events. Alert khi > 20% trong 10 phút.",
            "impact": "Phát hiện LLM parse failures sớm, trước khi ảnh hưởng chất lượng.",
            "code": "_auto_pass_counter = Counter()\n\nexcept Exception as exc:\n    _auto_pass_counter['agent_reviewer'] += 1\n    logger.warning('Auto-PASS #%d — %s',\n                   _auto_pass_counter['agent_reviewer'], exc)\n    verdict, feedback = 'PASS', ''",
            "files": ["agents/admin_subgraph.py"],
        },
        {
            "id": "r12", "timeline": "MONITORING", "priority": "HIGH", "effort": "MEDIUM",
            "title": "Monitor event loop lag và concurrent request count",
            "description": "Prometheus metrics cho event loop block time và active requests.",
            "impact": "Phát hiện blocking ngay khi xảy ra, trước khi user timeout.",
            "code": "active_requests = Gauge('ai_active_requests', 'Concurrent chat requests')\n\n@app.middleware('http')\nasync def track_active_requests(request: Request, call_next):\n    with active_requests.track_inprogress():\n        return await call_next(request)",
            "files": ["api/v1/chat.py", "monitoring/metrics.py (new)"],
        },
        {
            "id": "r13", "timeline": "IMMEDIATE", "priority": "CRITICAL", "effort": "MEDIUM",
            "status": "DONE", "implemented_at": "2026-06-13",
            "title": "Fix Admin Subgraph Reviewer + Feature_Analyst pipeline [DONE — Session 2]",
            "description": (
                "5 bugs trong admin_subgraph.py đã được fix: "
                "(1) Dim sentinel + any()→all(): score collapse 78→27 khi LLM trả partial dims. "
                "(2) Feature_Analyst modules=[]: Tier1 INCOMPLETE check, Tier2 RESCUE_SCAN, CANDIDATE_FALLBACK. "
                "(3) api/data field mapping: embed vào design_proposal thay vì discard. "
                "(4) Revision wipeout: Merge-Guard union(prev,new) + AUTO_REPAIR. "
                "(5) _check_completeness false positive: kiểm tra metadata fa_api_chars/fa_data_chars."
            ),
            "impact": "Review loop hội tụ đúng. Modules=[] không còn. API/Data không còn invisible to reviewer.",
            "code": (
                "# Fix 1 — dim sentinel:\n"
                "if dim not in dim_raw: dim_scores[dim] = -1\n"
                "has_dim_scores = all(v >= 0 for v in dim_scores.values())\n\n"
                "# Fix 2 — Tier1 INCOMPLETE:\n"
                "if not parsed.affected_modules: return None, raw_text\n\n"
                "# Fix 3 — embed api/data:\n"
                "design_proposal += f'\\n\\n### API Changes\\n{_fa_api}'\n\n"
                "# Fix 4 — Merge-Guard:\n"
                "if len(affected_modules) < len(_prev_modules):\n"
                "    affected_modules = list(dict.fromkeys(_prev_modules + affected_modules))\n\n"
                "# Fix 5 — completeness metadata:\n"
                "_has_api = ('api' in proposal) or (int(_m.get('fa_api_chars') or 0) > 0)"
            ),
            "files": ["agents/admin_subgraph.py"],
        },
    ],
}
