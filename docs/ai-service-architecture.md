# Gift-Shop AI Service — Architecture

## Overview

The AI Service is an independent FastAPI backend that hosts all LangGraph agents, RAG pipelines, and LLM orchestration for the Gift-Shop POS system. It is separated from the main POS backend (`gift-shop/backend/`) to allow independent scaling, deployment, and version management.

```
┌──────────────────────────────────────────┐
│            gift-shop/                    │
│  ┌──────────────┐  ┌──────────────────┐  │
│  │  backend/    │  │  frontend/       │  │
│  │  (Node.js    │  │  (React + Vite   │  │
│  │   port 3001) │  │   port 3000)     │  │
│  └──────┬───────┘  └────────┬─────────┘  │
│         │ HTTP              │ HTTP        │
└─────────┼───────────────────┼────────────┘
          │                   │
          ▼ AI_SERVER_URL      ▼ AI_SERVER_URL
┌─────────────────────────────────────────────────────┐
│              ai-service/  (port 8000)               │
│                                                     │
│  FastAPI app.py                                     │
│  ├── /api/v1/health       GET                       │
│  ├── /api/v1/version      GET                       │
│  ├── /api/v1/chat         POST (SSE)                │
│  ├── /api/v1/analyze-email POST                     │
│  ├── /api/v1/rag/search   POST                      │
│  ├── /pipeline/*                                    │
│  ├── /cache/*                                       │
│  ├── /observability/*                               │
│  ├── /model-router/*                                │
│  └── /workspace/*                                   │
│                                                     │
│  orchestrator_graph (LangGraph)                     │
│  ├── USER_CHAT → user_subgraph                      │
│  └── ADMIN_EMAIL → admin_subgraph                   │
│                                                     │
│  ChromaDB (embedded)                                │
│  ├── business_collection   (docs, PDFs, markdown)   │
│  └── source_code_collection (Python, JS, TS, SQL)   │
└─────────────────────────────────────────────────────┘
          │
          ▼ HTTP :11434
┌─────────────────────┐
│  Ollama (local)     │
│  ├── hermes3:8b     │  ← intake / classification
│  ├── qwen2.5:7b     │  ← expert analysis
│  └── bge-m3         │  ← embeddings
└─────────────────────┘
```

---

## Agent Topology

### USER_CHAT Pipeline

```
POST /api/v1/chat  (SSE stream)
        │
        ▼
  Request_Classifier  (heuristic, no LLM)
        │
        ▼
  user_subgraph
    │
    ├── Request_Intake (hermes3:8b — classify + keywords)
    │       │
    │   [route by category]
    │    ├── RAG_Error_Expert
    │    ├── RAG_Database_Expert
    │    ├── RAG_Feature_Expert
    │    └── RAG_General_Expert
    │           │
    └── Guardrails_Response (scope + anti-hallucination)
```

SSE events emitted:
| Event | When |
|-------|------|
| `status` | Cache check, classification start, KB lookup |
| `classified` | After intake node assigns category |
| `response` | After expert node generates answer |
| `error` | On any pipeline failure |
| `done` | Always at end |

### ADMIN_EMAIL Pipeline

```
POST /api/v1/analyze-email  (sync JSON)
        │
        ▼
  Request_Classifier
        │
        ▼
  admin_subgraph
    │
    ├── Email_Classifier (hermes3:8b)
    │       │
    │   [route by email_category]
    │    ├── Feature_Analyst     (feature_request)
    │    ├── Support_Handler     (support_request)
    │    ├── Business_Analyst    (business_request)
    │    └── Agent_Investigator  (bug_report / other)
    │           │
    ├── Agent_Reviewer  (QA — PASS or REVISION_NEEDED, max 2 revisions)
    │           │
    ├── Global_Reviewer  (hallucination + completeness + quality gate)
    │           │  approved AND score >= 80
    └── Agent_Reporter  (final report + email draft)
```

Email categories:
| Category | Routed to |
|----------|-----------|
| `feature_request` | Feature_Analyst → 4 deliverables |
| `bug_report` | Agent_Investigator → root cause |
| `support_request` | Support_Handler → resolution |
| `business_request` | Business_Analyst → impact |
| `other` | Support_Handler (fallback) |

---

## API Reference

### `GET /api/v1/health`

Returns service health status.

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "llm": "connected",
  "llm_config": {"intake": {...}, "expert": {...}},
  "vector_db": "connected",
  "vector_db_info": {"collections": ["business_collection", "source_code_collection"]},
  "langsmith": "configured",
  "pipeline": {"running": true, "files_tracked": 42},
  "workspace": {"running": true, "mail_in": 0},
  "observability": {"total_traces": 100, "cache_hit_rate": 0.45}
}
```

### `GET /api/v1/version`

```json
{
  "service": "gift-shop-ai-service",
  "version": "1.0.0",
  "api_prefix": "/api/v1",
  "intake_model": "hermes3:8b",
  "expert_model": "qwen2.5:7b",
  "embedding_model": "bge-m3"
}
```

### `POST /api/v1/chat`

**Request:**
```json
{"message": "Làm thế nào để mở ca làm việc?", "session_id": "abc123"}
```

**Response:** `text/event-stream` — see SSE events table above.

### `POST /api/v1/analyze-email`

**Request:**
```json
{
  "body":     "Kính gửi đội kỹ thuật, hệ thống POS báo lỗi khi in hoá đơn...",
  "subject":  "Lỗi in hoá đơn",
  "sender":   "manager@gift-shop.vn",
  "priority": "high"
}
```

**Response:**
```json
{
  "success": true,
  "email_category": "bug_report",
  "email_category_confidence": 0.92,
  "final_report": "## Phân tích lỗi\n...",
  "email_draft": "Kính gửi anh/chị...",
  "review_score": 88,
  "review_approved": true,
  "processing_time_ms": 4521
}
```

### `POST /api/v1/rag/search`

**Request:**
```json
{"query": "quy trình mở ca", "collection": "business_collection", "top_k": 3}
```

**Response:**
```json
{
  "query": "quy trình mở ca",
  "results": [
    {
      "collection": "business_collection",
      "rank": 1,
      "score": 0.8734,
      "content": "...",
      "metadata": {"source": "pos-manual.md", "chunk_index": 5}
    }
  ],
  "total": 3
}
```

---

## Configuration

All configuration is via environment variables (`.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `AI_HOST` | `0.0.0.0` | Server bind address |
| `AI_PORT` | `8000` | Server port |
| `AI_RELOAD` | `false` | Uvicorn hot-reload |
| `OLLAMA_API_BASE` | `http://localhost:11434` | Ollama endpoint |
| `LLM_INTAKE_MODEL` | `hermes3:8b` | Classification LLM |
| `LLM_EXPERT_MODEL` | `qwen2.5:7b` | Analysis LLM |
| `LLM_EMBEDDING_MODEL` | `bge-m3` | Embedding model |
| `LANGCHAIN_TRACING_V2` | `false` | Enable LangSmith |
| `LANGCHAIN_API_KEY` | _(required if tracing on)_ | LangSmith key |
| `CORS_ORIGINS` | `http://localhost:3000,...` | Allowed CORS origins |
| `WORK_DIR` | `D:\Work` | Mail workspace root |

### gift-shop/.env additions

Add these to `gift-shop/.env` so POS components can reach the AI Service:

```env
AI_SERVER_URL=http://localhost:8000
```

---

## Running

### Local development

```powershell
cd D:\Source\ai-service
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### Docker

```bash
cd D:\Source\ai-service
docker build -t gift-shop-ai-service .
docker-compose up
```

### LangGraph Studio

```powershell
cd D:\Source\ai-service
langgraph dev
# Open https://smith.langchain.com/studio → select "orchestrator_graph"
```

---

## File Structure

```
ai-service/
├── app.py                      ← FastAPI entry point
├── orchestrator.py             ← Central orchestrator graph
├── workflow.py                 ← Legacy workflow graph (user chat)
├── graphs.py                   ← LangGraph Studio entry points
├── llm_router.py               ← LLM provider router (Ollama/OpenAI/Anthropic)
├── vector_store.py             ← ChromaDB RAG (LocalKnowledgeBase)
├── semantic_cache.py           ← Vector semantic cache
├── observability.py            ← LangSmith tracing wrapper
├── data_pipeline.py            ← Background file ingestion
├── workspace_manager.py        ← Mail workspace file watcher
├── config.yaml                 ← Static configuration
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env                        ← Local config (not committed)
├── .env.example                ← Template (committed)
│
├── agents/
│   ├── state.py                ← SystemState, EmailCategory, ReviewResult
│   ├── intake.py               ← Request_Intake node
│   ├── experts.py              ← Expert nodes (Error, DB, Feature, General)
│   ├── user_subgraph.py        ← USER_CHAT sub-graph
│   └── admin_subgraph.py       ← ADMIN_EMAIL sub-graph (Email_Classifier,
│                                  Feature_Analyst, Support_Handler,
│                                  Business_Analyst, Agent_Investigator,
│                                  Agent_Reviewer, Global_Reviewer,
│                                  Agent_Reporter)
│
├── api/
│   ├── __init__.py
│   └── v1/
│       ├── __init__.py
│       ├── router.py           ← Assembles all v1 routers
│       ├── health.py           ← GET /api/v1/health, /api/v1/version
│       ├── chat.py             ← POST /api/v1/chat (SSE)
│       ├── email.py            ← POST /api/v1/analyze-email
│       └── rag.py              ← POST /api/v1/rag/search
│
└── docs/
    └── ai-service-architecture.md   ← This file
```

---

## Semantic Cache

Responses are cached in a vector similarity cache (ChromaDB + bge-m3 embeddings). Cache hits return in < 200ms. Similarity threshold: 0.85 (configurable).

## Global Reviewer QA Gate

All ADMIN_EMAIL analyses pass through the `Global_Reviewer` node before `Agent_Reporter`:

- **Programmatic checks:** language match (Vietnamese/English), section completeness
- **LLM checks:** hallucination detection, logical consistency
- **Score threshold:** `approved AND score >= 80` → pass to reporter
- **Retry:** max 1 retry per email (force-through to prevent infinite loops)

## LangSmith Integration

When `LANGCHAIN_TRACING_V2=true`, every pipeline run is traced to LangSmith:
- Project: `gift-shop-ai-service`
- All nodes are `@traceable` decorated
- Cache hits/misses are logged
- Review scores and issues are tagged
