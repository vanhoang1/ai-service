# Gift-Shop AI Service

Multi-agent AI backend cho hệ thống POS Gift-Shop. Xây dựng trên **LangGraph** + **FastAPI**, chạy hoàn toàn local với Ollama hoặc kết nối cloud LLM (OpenAI, Anthropic, Gemini).

---

## Mục lục

- [Tổng quan](#tổng-quan)
- [Kiến trúc](#kiến-trúc)
- [Cài đặt](#cài-đặt)
- [Cấu hình](#cấu-hình)
- [Chạy server](#chạy-server)
- [API Endpoints](#api-endpoints)
- [Knowledge Base](#knowledge-base)
- [LLM Providers](#llm-providers)
- [LangSmith Tracing](#langsmith-tracing)
- [Docker](#docker)
- [LangGraph Studio](#langgraph-studio)
- [Development](#development)

---

## Tổng quan

Gift-Shop AI Service là một **LangGraph multi-agent system** phục vụ hai luồng xử lý chính:

| Luồng | Endpoint | Mô tả |
|---|---|---|
| **USER_CHAT** | `POST /api/v1/chat` | Chatbot trả lời câu hỏi nghiệp vụ POS qua SSE stream |
| **ADMIN_EMAIL** | `POST /api/v1/analyze-email` | Phân tích email admin (báo lỗi, feature request, hỗ trợ) → báo cáo kỹ thuật |

Toàn bộ agent chạy trong một FastAPI process duy nhất. Vector store dùng ChromaDB embedded (không cần server riêng).

---

## Kiến trúc

### Orchestrator (Entry Point)

```
POST /api/v1/chat          → USER_CHAT pipeline   (SSE stream)
POST /api/v1/analyze-email → ADMIN_EMAIL pipeline  (sync JSON)
         │
         ▼
  Request_Classifier    ← heuristic router, zero LLM call
         │
   ┌─────┴─────┐
   ▼           ▼
USER_CHAT  ADMIN_EMAIL
```

### USER_CHAT Pipeline (`agents/user_subgraph.py`)

```
Request_Intake (hermes3:8b — phân loại + trích keyword)
    │
    │  route by category
    ├── RAG_Error_Expert      (source_code collection)
    ├── RAG_Database_Expert   (business collection)
    ├── RAG_Feature_Expert    (business + technical)
    └── RAG_General_Expert    (business collection)
              │
    Guardrails_Response       (kiểm tra scope + chống hallucination)
```

### ADMIN_EMAIL Pipeline — Coordinator-Centric Architecture (`agents/admin_subgraph.py`)

```
Investigation_Coordinator   [planning phase]
    │  next_action = first analyst | Human_Review
    │
    ├─ Business_Analyst  ──┐
    ├─ Support_Analyst   ──┤→ Coordinator [dispatch phase] → next analyst
    ├─ Technical_Analyst ──┘
    │
    Evidence_Collector → Coordinator
    │
    Root_Cause_Analyzer → Coordinator
    │
    ├─ Global_Reviewer (score only) → Reporter → Evaluator → END
    └─ Human_Review                 → Evaluator → END
```

**Routing theo email category:**

| Category | Analysts chạy |
|---|---|
| `feature_request` | Business + Technical |
| `bug_report` | Business + Support + Technical |
| `support_request` | Business + Support |
| `business_request` | Business |
| `investigation_request` | Business + Support + Technical |
| `general_question` | Business |

**Quality Gate:** Global_Reviewer chấm điểm 0–100 (Completeness 40pt + Writing 30pt + Consistency 30pt). Investigation_Coordinator kiểm tra hallucination và cross-validate claims so với KB trước khi cho qua Global_Reviewer.

### Cấu trúc thư mục

```
ai-service/
├── app.py                    # FastAPI entry point + lifespan
├── orchestrator.py           # Heuristic router (zero LLM)
├── graphs.py                 # LangGraph exports (orchestrator + ingestion)
├── langgraph.json            # LangGraph Server config
├── config.yaml               # Model config (thay đổi không cần restart)
│
├── agents/
│   ├── state.py              # SystemState TypedDict (shared across all nodes)
│   ├── admin_subgraph.py     # ADMIN_EMAIL pipeline (coordinator-centric)
│   ├── user_subgraph.py      # USER_CHAT pipeline
│   ├── intake.py             # Request_Intake node
│   ├── experts.py            # RAG Expert nodes
│   ├── investigation_state.py# Investigation-specific state fields
│   ├── knowledge_retrieval.py# KB retrieval orchestrator
│   └── knowledge_boundary.py # Out-of-scope detection
│
├── api/v1/
│   ├── chat.py               # SSE chat endpoint
│   ├── email.py              # Admin email analysis
│   ├── kb.py                 # KB management (upload, index, reset)
│   ├── rag.py                # Semantic search
│   ├── health.py             # Health check
│   └── evaluation_api.py     # Evaluation framework
│
├── core/
│   └── ai_gateway/           # LOCAL/REMOTE gateway abstraction
│       ├── factory.py
│       ├── local_gateway.py   # Runs agents in-process
│       └── remote_gateway.py  # Forwards to AI Platform
│
├── plugins/                  # Agent plugin system
│   ├── business.py
│   ├── support.py
│   ├── technical.py
│   ├── evidence.py
│   ├── root_cause.py
│   ├── review.py
│   └── reporter.py
│
├── kb_config.py              # Single source of truth: tất cả KB paths
├── kb_meta_db.py             # SQLite metadata (upload tracking)
├── kb_registry.py            # KB lifecycle (build → publish → live)
├── kb_builder.py             # Standalone KB builder script
├── kb_generator.py           # Documentation-first KB generator
├── vector_store.py           # ChromaDB wrapper
├── llm_router.py             # LLM provider switching
├── data_pipeline.py          # APScheduler + Watchdog incremental ingestion
├── semantic_cache.py         # SQLite cosine-similarity cache (TTL 1h)
├── observability.py          # Local SQLite trace store
├── workspace_manager.py      # Mail-in/out file watcher
├── evaluation_store.py       # Evaluation result persistence
└── investigation_db.py       # Investigation metadata SQLite
```

---

## Cài đặt

### Yêu cầu

- Python ≥ 3.11
- [Ollama](https://ollama.com/) (cho local LLM)
- Git

### Pull Ollama models

```bash
ollama pull hermes3:8b      # Intake agent (classification, JSON)
ollama pull qwen2.5:7b      # Expert agents (deep analysis)
ollama pull bge-m3           # Embedding model (RAG + semantic cache)
```

### Cài đặt package

```bash
# Clone repo
git clone https://github.com/vanhoang1/ai-service.git
cd ai-service

# Cài đặt với dev tools (cần cho langgraph dev)
pip install -e ".[dev]"

# Hoặc chỉ cài production dependencies
pip install -e .

# Cài thêm provider (tuỳ chọn)
pip install -e ".[openai]"       # OpenAI / Azure
pip install -e ".[anthropic]"    # Claude
pip install -e ".[gemini]"       # Gemini
pip install -e ".[all-providers]" # Tất cả
```

### Cấu hình môi trường

```bash
cp .env.example .env
# Chỉnh sửa .env theo hướng dẫn bên trong
```

Minimum cho local Ollama — chỉ cần đặt:
```env
OLLAMA_API_BASE=http://localhost:11434
```

---

## Cấu hình

### `.env` — Biến môi trường

| Biến | Mặc định | Mô tả |
|---|---|---|
| `OLLAMA_API_BASE` | `http://localhost:11434` | URL Ollama server |
| `AI_MODE` | `LOCAL` | `LOCAL` (in-process) hoặc `REMOTE` (forward to AI Platform) |
| `AI_PLATFORM_URL` | `http://localhost:9000` | URL của AI Platform (chỉ dùng khi `AI_MODE=REMOTE`) |
| `WORK_DIR` | `/work` | Thư mục mail_in / mail_out / investigation.db |
| `KB_META_DB_PATH` | `./kb_meta.db` | SQLite metadata (bỏ trống = dùng mặc định) |
| `KB_CHROMA_PATH` | `./chroma_db` | Thư mục ChromaDB vector store |
| `LANGCHAIN_TRACING_V2` | `false` | Bật LangSmith tracing |
| `LANGCHAIN_API_KEY` | *(để trống)* | LangSmith API key |

### `config.yaml` — Cấu hình model LLM

Đây là cách thay đổi model **không cần restart server**:

```yaml
llm:
  intake:
    provider: ollama      # ollama | openai | anthropic | gemini
    model: hermes3:8b
    temperature: 0

  expert:
    provider: ollama
    model: qwen2.5:7b
    temperature: 0.2

  embedding:
    provider: ollama
    model: bge-m3
```

Sau khi sửa `config.yaml`, reload không cần restart:
```bash
curl -X POST http://localhost:8000/model-router/reload
```

---

## Chạy server

### Local (hot-reload)

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### Hoặc qua Python entry point

```bash
python app.py
```

Server khởi động theo thứ tự:
1. Load `.env`
2. `init_db()` — khởi tạo KB metadata SQLite (fail-fast nếu path sai)
3. AI Gateway init (LOCAL/REMOTE)
4. Data pipeline start (APScheduler + Watchdog)
5. Workspace manager start (mail watcher)
6. KB startup self-check (background thread)
7. API Ready → `http://localhost:8000`

---

## API Endpoints

### Core

| Method | Path | Mô tả |
|---|---|---|
| `GET` | `/api/v1/health` | Trạng thái LLM, ChromaDB, LangSmith, pipeline |
| `GET` | `/api/v1/version` | Thông tin version |
| `POST` | `/api/v1/chat` | SSE chat stream (USER_CHAT pipeline) |
| `POST` | `/api/v1/analyze-email` | Phân tích email admin (sync JSON) |
| `POST` | `/api/v1/rag/search` | Semantic search trong ChromaDB |

### Knowledge Base Management

| Method | Path | Mô tả |
|---|---|---|
| `POST` | `/api/v1/kb/upload` | Upload tài liệu lên KB |
| `POST` | `/api/v1/kb/index` | Trigger indexing thủ công |
| `POST` | `/api/v1/kb/reset` | Xoá và rebuild KB |
| `GET` | `/api/v1/kb/status` | Trạng thái KB collections |
| `GET` | `/api/v1/kb/debug` | Debug info (paths, sizes, doc counts) |

### Management

| Method | Path | Mô tả |
|---|---|---|
| `POST` | `/pipeline/trigger` | Trigger data pipeline thủ công |
| `GET` | `/cache/stats` | Semantic cache statistics |
| `GET` | `/observability/traces` | Local trace logs (SQLite) |
| `POST` | `/model-router/reload` | Hot-reload model config từ `config.yaml` |
| `GET` | `/kb-generator/status` | KB generator status |
| `POST` | `/kb-generator/trigger` | Trigger KB generation |
| `GET` | `/workflow/events/{run_id}` | SSE stream workflow events |
| `GET` | `/docs` | Swagger UI |

### Ví dụ gọi API

```bash
# Chat
curl -N -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Làm thế nào để mở ca làm việc?"}'

# Phân tích email admin
curl -X POST http://localhost:8000/api/v1/analyze-email \
  -H "Content-Type: application/json" \
  -d '{
    "subject": "Lỗi màn hình POS không in được hoá đơn",
    "body": "Kính gửi đội kỹ thuật, kể từ sáng nay hệ thống POS tại quầy 3 không in được hoá đơn...",
    "from": "manager@gift-shop.vn"
  }'

# Semantic search
curl -X POST http://localhost:8000/api/v1/rag/search \
  -H "Content-Type: application/json" \
  -d '{"query": "quy trình đóng ca", "collection": "business", "top_k": 5}'
```

---

## Knowledge Base

### Cấu trúc 3 collections

| Collection | Nội dung | Ai ghi |
|---|---|---|
| `business_collection` | Tài liệu nghiệp vụ (.txt, .md, .pdf) + workflow docs | `data_pipeline` + `kb_generator` |
| `technical_collection` | Docs được generate từ source code (module, API, DB, architecture) | `kb_generator` |
| `source_code_collection` | Raw source code chunks | `data_pipeline` (legacy) |

### KB Builder (standalone script)

```bash
# Build KB lần đầu (hoặc rebuild hoàn toàn)
python kb_builder.py

# Build chạy nền
python kb_builder.py &
```

KB builder sử dụng Documentation-First approach:
1. Scan `SOURCE_CODE_ROOT` → phân loại file (route/service/model/workflow/db)
2. Với LangGraph files: static topology extraction (không dùng LLM)
3. Với các file khác: LLM generate structured Markdown docs
4. `SemanticMarkdownChunker` chia theo heading `##`
5. Embed vào `technical_collection` (code docs) hoặc `business_collection` (workflows)
6. Ghi fingerprint SHA-256 → lần sau chỉ regenerate file đã thay đổi

### Upload tài liệu

```bash
# Upload file tài liệu nghiệp vụ
curl -X POST http://localhost:8000/api/v1/kb/upload \
  -F "file=@docs/quy_trinh_ban_hang.pdf"
```

### Query KB trong agent code

```python
from agents.knowledge_retrieval import query_kb

# Trong node của admin_subgraph
ctx = query_kb("business", "quy trình xử lý đổi trả", top_k=3)
ctx = query_kb("technical", "OrderService API methods", top_k=3)
```

---

## LLM Providers

### Chuyển sang OpenAI

```yaml
# config.yaml
llm:
  intake:
    provider: openai
    model: gpt-4o-mini
    temperature: 0
  expert:
    provider: openai
    model: gpt-4o
    temperature: 0.2
  embedding:
    provider: openai
    model: text-embedding-3-small
```

```env
# .env
OPENAI_API_KEY=sk-...
```

### Chuyển sang Anthropic (Claude)

```yaml
# config.yaml
llm:
  expert:
    provider: anthropic
    model: claude-opus-4-8
    temperature: 0.2
```

```env
# .env
ANTHROPIC_API_KEY=sk-ant-...
```

### Hot-reload sau khi sửa

```bash
curl -X POST http://localhost:8000/model-router/reload
```

### Sử dụng trong code

```python
from llm_router import LLMRouter

llm        = LLMRouter.get("intake")      # classification / JSON parsing
llm        = LLMRouter.get("expert")      # deep analysis / generation
embeddings = LLMRouter.get_embedding_model()
```

---

## LangSmith Tracing

Tất cả agent nodes được đánh dấu `@traceable` — khi bật tracing, toàn bộ pipeline được ghi lên LangSmith.

### Bật tracing

```env
# .env
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_...   # Key từ smith.langchain.com/settings
LANGCHAIN_PROJECT=gift-shop-ai-service
```

Restart server sau khi thay đổi. Traces sẽ xuất hiện tại `https://smith.langchain.com`.

### Nodes được trace

- `Request_Intake` (intake.py)
- Tất cả Expert nodes (experts.py)
- Tất cả Investigation nodes (admin_subgraph.py)
- `delete_vectors` + `embed_and_store` (data_pipeline.py)

### Local traces (không cần LangSmith)

```bash
GET /observability/traces    # xem SQLite trace log tại traces.db
```

---

## Docker

### Chạy toàn bộ stack

```bash
docker-compose up
```

### Chỉ chạy AI Service (dùng Ollama trên host)

```bash
docker-compose up ai-service
```

Yêu cầu: Ollama đang chạy trên máy host. Container sẽ kết nối qua `host.docker.internal:11434`.

### Build image thủ công

```bash
docker build -t gift-shop-ai-service:latest .
docker run -p 8000:8000 --env-file .env gift-shop-ai-service:latest
```

---

## LangGraph Studio

LangGraph Studio cho phép visualize graph và test agent theo từng node.

```bash
# Cài langgraph-cli (đã có trong [dev])
pip install -e ".[dev]"

# Chạy LangGraph Studio
langgraph dev
```

Hai graphs được export qua `langgraph.json`:
- `orchestrator_graph` — main pipeline (USER_CHAT + ADMIN_EMAIL)
- `ingestion_graph` — standalone data ingestion pipeline

---

## Development

### Lint

```bash
ruff check .
ruff check . --fix   # auto-fix
```

### Tests

```bash
pytest
pytest tests/test_investigation_pipeline.py -v   # chạy test cụ thể
pytest -k "test_chat"                             # filter theo tên
```

### Smoke test KB

```bash
python kb_smoke_tests.py
```

### Cấu trúc State

`SystemState` (`agents/state.py`) là TypedDict `total=False` — tất cả nodes nhận toàn bộ state và trả về `dict` (partial update):

```python
# User chat fields
category, search_keywords, context, final_response, guardrail_passed

# Admin investigation fields
investigation_id, email_category, technical_analysis
evidence_list, root_causes, root_cause_confidence

# Coordinator fields
coordinator_context, coordinator_iteration, next_action
known_objects, unknown_objects, scope_status

# Review fields
global_review_score, global_review_approved, human_questions

# Output fields
final_report, email_draft
```

### Thêm agent node mới

1. Implement node function: `def my_node(state: SystemState) -> dict:`
2. Thêm vào graph trong `admin_subgraph.py` hoặc `user_subgraph.py`
3. Đăng ký edge trong `StateGraph`
4. Nếu cần KB: dùng `query_kb()` từ `agents/knowledge_retrieval.py`

### AI Gateway Modes

```
AI_MODE=LOCAL   → LocalAIGateway  — chạy LangGraph agents in-process
AI_MODE=REMOTE  → RemoteAIGateway — forward calls đến AI Platform (port 9000)
```

Switch mode bằng `.env` và restart.

---

## Liên quan

- [AI Platform](https://github.com/vanhoang1/ai-platform) — Shared AI inference server (chạy song song với service này ở port 9000)
- [LangGraph Docs](https://langchain-ai.github.io/langgraph/)
- [LangSmith](https://smith.langchain.com)
- [Ollama](https://ollama.com)
