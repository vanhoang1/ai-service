# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (editable + dev tools for langgraph dev)
pip install -e ".[dev]"

# Run FastAPI server (hot-reload)
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Run LangGraph Studio (visual graph explorer + test runner)
langgraph dev

# Lint
ruff check .

# Tests
pytest

# Docker
docker-compose up
docker-compose up ai-service   # AI service only (uses host Ollama)

# Hot-reload model config without restart
curl -X POST http://localhost:8000/model-router/reload
```

## Architecture

This is a **LangGraph multi-agent service** for a Gift-Shop POS system. All agents run inside a single FastAPI app (`app.py`) and share a common state schema.

### Entry Point

```
POST /api/v1/chat         → USER_CHAT pipeline   (SSE stream)
POST /api/v1/analyze-email→ ADMIN_EMAIL pipeline (sync JSON)
```

Both routes invoke `orchestrator_graph` (`orchestrator.py`) which is a heuristic-only router (zero LLM call) that branches into one of two compiled sub-graphs:

### USER_CHAT Pipeline (`agents/user_subgraph.py`)

```
Request_Intake (intake model — classify + keywords)
  └─[category]─► RAG_*_Expert (expert model + ChromaDB)
                  └─► Guardrails_Response
```

### ADMIN_EMAIL Pipeline (`agents/admin_subgraph.py`)

Category-specific pipelines, all converging at Global_Reviewer:

| email_category | Node sequence |
|---|---|
| `feature_request` | Email_Classifier → Business_Analyst → Feature_Analyst → Technical_Analyst → Evidence_Collector → Root_Cause_Analyzer → Global_Reviewer |
| `bug_report` | Email_Classifier → Business_Analyst → Support_Analyst → Technical_Analyst → Evidence_Collector → Root_Cause_Analyzer → Global_Reviewer |
| `support_request` | Email_Classifier → Support_Analyst → Technical_Analyst → Global_Reviewer |
| `business_request` | Email_Classifier → Business_Analyst → Global_Reviewer |

Global_Reviewer scores 0–100 across 7 dimensions. On rejection it routes back to the specific node that owns the hallucinated field (`revision_target`). Approval requires `score ≥ 80`. After `MAX_GLOBAL_REVIEW_ITERATIONS=3` it escalates to Human_Review.

### LangGraph Graph Exports (`graphs.py` / `langgraph.json`)

Two compiled graphs are exported for LangGraph Server:
- `orchestrator_graph` — main entry (USER_CHAT + ADMIN_EMAIL)
- `ingestion_graph` — standalone data ingestion pipeline

### State (`agents/state.py`)

Single `SystemState` TypedDict (`total=False`) flows through all nodes. Key field groups:
- **User branch**: `category`, `search_keywords`, `context`, `final_response`, `guardrail_passed`
- **Admin branch — feature**: `feature_summary`, `system_impact`, `affected_modules`, `design_proposal`
- **Admin branch — investigation**: `technical_analysis`, `evidence_list`, `root_causes`, `root_cause_confidence`
- **Admin branch — review**: `global_review_score`, `global_review_approved`, `global_review_iterations`, `revision_target`, `retry_count`
- **Admin branch — output**: `final_report`, `email_draft`

All nodes return a `dict` (partial state update, not the full state).

### LLM Access (`llm_router.py`)

All agents call LLM exclusively via:
```python
llm = LLMRouter.get("intake")   # classification / JSON parsing
llm = LLMRouter.get("expert")   # deep analysis / generation
embeddings = LLMRouter.get_embedding_model()
```

Model provider and model name come from `config.yaml` (primary) or `.env` (fallback). Change `config.yaml` and call `POST /model-router/reload` to switch models at runtime without restarting.

Default models (Ollama local): `hermes3:8b` (intake), `qwen2.5:7b` (expert), `bge-m3` (embedding).

### Knowledge Base (`vector_store.py`)

Embedded ChromaDB with three collections:

| Collection | Content | Who writes |
|---|---|---|
| `business_collection` | Business docs (`.txt`, `.md`, `.pdf`) + workflow docs | `data_pipeline` + `kb_generator` |
| `source_code_collection` | Raw source code chunks | `data_pipeline` (legacy) |
| `technical_collection` | Generated module/API/DB/architecture docs | `kb_generator` only |

In admin_subgraph nodes, query KB via the module-local helper:
```python
ctx = _tool_query_kb("business", query, top_k=3)
ctx = _tool_query_kb("source_code", query, top_k=3)
ctx = _tool_query_kb("technical", query, top_k=3)
```

`ingest_generated_documents(chunks)` — accepts pre-chunked `GeneratedChunk` objects from `kb_generator`, deletes stale entries by `source_file`/`doc_file` metadata before inserting.

### Documentation-First KB Generator (`kb_generator.py`)

On startup, runs in a background thread to build a **structured knowledge base from source code** rather than embedding raw code. Flow:

```
SOURCE_CODE_ROOT scan → classify files (route/service/model/workflow/db)
  → LangGraph files: static topology extraction (no LLM)
  → other files: LLM generates structured Markdown
  → SemanticMarkdownChunker splits by ## heading (not by character)
  → embed into business_collection (workflows) or technical_collection (everything else)
  → write fingerprint (SHA-256) to knowledge/cache/fingerprints.db
  → subsequent startups: only regenerate changed files
```

Generated docs land in `knowledge/{business,technical,api,database,workflows,architecture,generated}/`.

Management endpoints: `GET /kb-generator/status`, `POST /kb-generator/trigger`, `POST /kb-generator/update-file`.

**One-time bootstrap** — after the first successful build the file `knowledge/cache/kb_initialized.flag` is written. On all subsequent startups the generator detects this flag and enters READ ONLY mode (skips all indexing). To force a rebuild: `POST /kb-generator/admin/rebuild` (deletes flag, re-runs full pipeline, re-seals with flag).

Config (`.env`): `DOCUMENT_ROOT`, `SOURCE_CODE_ROOT`, `AUTO_GENERATE_DOCUMENTS`, `AUTO_GENERATE_WORKFLOWS`, `AUTO_GENERATE_ARCHITECTURE`, `AUTO_GENERATE_API_CATALOG`, `AUTO_GENERATE_DATABASE_DOCS`, `KB_AUTO_BOOTSTRAP`, `KB_REBUILD_ON_START`, `KB_WATCH_MODE`, `KB_READ_ONLY`.

### Automated Ingestion (`data_pipeline.py`)

APScheduler (5-min scan) + Watchdog (FS events) → incremental upsert into ChromaDB. Files tracked via SQLite hash store. Expose via `POST /pipeline/trigger`.

### Semantic Cache (`semantic_cache.py`)

SQLite-backed cosine-similarity cache (threshold 0.95, TTL 1h) sits in front of the USER_CHAT pipeline. Cache is invalidated when KB is updated.

### Workspace File Watcher (`workspace_manager.py`)

Watches `D:\Work\mail_in/` for incoming `.json`/`.txt` email files, runs the full ADMIN_EMAIL pipeline, and writes results to `D:\Work\mail_out/`.

## Key Constants in `agents/admin_subgraph.py`

```python
MAX_REVIEW_ITERATIONS        = 2   # Agent_Reviewer loop (bug path)
MAX_GLOBAL_REVIEW_ITERATIONS = 3   # Global_Reviewer retry budget
REPORTER_MIN_SCORE           = 60  # Force-through floor for Agent_Reporter
```

Feature_Analyst output minimums (enforced programmatically via OUTPUT_RULES_CHECK):
- `feature_summary` ≥ 120 chars, 2–4 sentences
- `system_impact` ≥ 200 chars
- `design_proposal` ≥ 250 chars
- `affected_modules` ≥ 2 entries (synthetic fallback via `_infer_modules_from_feature()`)

## Observability

- **LangSmith**: `@traceable` on every node — enable with `LANGCHAIN_TRACING_V2=true` in `.env`
- **Local traces**: SQLite `traces.db`, view at `GET /observability/traces`
- **Workflow**: SSE stream at `GET /workflow/events/{run_id}`

## Environment Setup

Copy `.env.example` to `.env`. Minimum required for local Ollama:
```
OLLAMA_API_BASE=http://localhost:11434
```
For cloud providers, add the corresponding `*_API_KEY`. Ollama models `hermes3:8b`, `qwen2.5:7b`, and `bge-m3` must be pulled before first run.
