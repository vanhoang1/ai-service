# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (editable + dev tools for langgraph dev)
pip install -e ".[dev]"
pip install -e ".[openai]"        # or [anthropic] / [gemini] / [all-providers]

# Run FastAPI server (hot-reload)
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Run LangGraph Studio (visual graph explorer + test runner)
langgraph dev

# Lint
ruff check .
ruff check . --fix

# Tests
pytest
pytest tests/test_investigation_pipeline.py -v
pytest -k "test_chat"

# Build the knowledge base (standalone script — NOT triggered by app.py anymore)
python kb_builder.py

# Smoke-test KB collections
python kb_smoke_tests.py

# Hot-reload LLM config from config.yaml without restart
curl -X POST http://localhost:8000/model-router/reload

# Docker
docker-compose up
docker-compose up ai-service   # AI service only (uses host Ollama via host.docker.internal)
```

## Architecture

This is a **LangGraph multi-agent service** for a Gift-Shop POS system. All agents run inside one FastAPI process (`app.py`) sharing a single state schema (`agents/state.py::SystemState`). Two compiled graphs are exported for LangGraph Server via `langgraph.json` → `graphs.py`: `orchestrator_graph` (main) and `ingestion_graph` (standalone file-ingestion pipeline).

### Entry point / routing

```
POST /api/v1/chat          → USER_CHAT pipeline   (SSE stream)
POST /api/v1/analyze-email → ADMIN_EMAIL pipeline (sync JSON)
```

Both hit `orchestrator_graph` (`orchestrator.py`), whose only node is `Request_Classifier` — a **heuristic router, zero LLM calls** — which branches to `user_subgraph` or `admin_subgraph` based on `request_type` (if the caller set it) or on formal-email signals scanned from the raw text (`_ADMIN_EMAIL_SIGNALS`).

### USER_CHAT pipeline (`agents/user_subgraph.py`)

```
Request_Intake (intake model — classify + extract keywords)
  └─[category]─► RAG_*_Expert (expert model + ChromaDB)
                  └─► Guardrails_Response
```

### ADMIN_EMAIL pipeline — Coordinator-centric (`agents/admin_subgraph.py`)

This is **not** a linear per-category chain. A single `Investigation_Coordinator` node is called repeatedly as a hub; every other node is a spoke that always returns to it:

```
START → Investigation_Coordinator (phase="planning")
           classify email → extract entities → build KB context (all 3 collections)
           → knowledge-boundary check (known/unknown entities → scope_status)
           → create investigation_plan, dispatch first analyst
              ↓
        [Business_Analyst | Support_Analyst | Technical_Analyst] ──► Coordinator (phase="dispatching")
              ↓ (repeats until plan["pending"] is empty)
        Evidence_Collector ──► Coordinator
              ↓
        Root_Cause_Analyzer ──► Coordinator
              ↓ next_action decided by _decide_next_action() stage machine
        Global_Reviewer (score only, never routes) ──► Coordinator ──► Reporter ──► Evaluator ──► END
        Human_Review (no LLM, packages coordinator content) ──► Evaluator ──► END
```

Key invariants (see module docstring in `admin_subgraph.py`):
- The coordinator is the **only** place agent outputs are merged into state (`_merge_agent_output`) — no agent reads another agent's raw output bag.
- Every agent's output passes through `agents/agent_contracts.py` (`validate_agent_contract` / `strip_to_contract`) — a per-agent field whitelist/blacklist enforced before merge, stripping any out-of-contract keys (e.g. Business_Analyst is forbidden from emitting `candidate_modules`, `root_cause_confidence`, etc.).
- Which analysts run is decided by email category via `_schedule_agents()` / `_create_investigation_plan()` (e.g. `bug_report` → business + support + technical; `general_question` → business only).
- `Global_Reviewer` can request a targeted retry of one prior agent (`retry_target`); `Root_Cause_Analyzer` failing verification retries `Technical_Analyst` once (`MAX_COORDINATOR_ITERATIONS = 2`).
- `consistency_validator()` auto-detects and auto-fixes contradictions in the `Human_Review` package (e.g. asking "which module?" when modules were already found) before it's finalized.
- **Plugin system** (`plugins/`, loaded by `plugins/plugin_loader.py` + `agents/capability_registry.py`): dropping a new `plugins/*.py` implementing `register(registry)` adds a new agent capability (e.g. a `Security_Analyst`) without touching the coordinator — auto-discovered at startup.

### AI Gateway (`core/ai_gateway/`)

All LLM/embedding/KB access from agent code goes through an `AIGateway` abstract interface (`interface.py`), never directly through Ollama/ChromaDB libraries. `factory.create_gateway()` picks the implementation once at startup based on `AI_MODE`:
- `AI_MODE=LOCAL` (default) → `LocalAIGateway` — wraps `LLMRouter` + ChromaDB in-process.
- `AI_MODE=REMOTE` → `RemoteAIGateway` — forwards calls over HTTP to a separate AI Platform service at `AI_PLATFORM_URL` (default `http://localhost:9000`).

Access the active gateway via `core.ai_gateway.get_ai_gateway()`; never instantiate a gateway outside `factory.py`.

### State (`agents/state.py`)

Single `SystemState` TypedDict (`total=False`) flows through the top-level orchestrator; the admin branch additionally uses the richer `InvestigationState` (`agents/investigation_state.py`). All nodes return a partial-update `dict`, never the full state. Notable field groups: user branch (`category`, `search_keywords`, `context`, `final_response`, `guardrail_passed`); admin coordinator (`investigation_plan`, `coordinator_phase`, `next_action`, `synthesis`, `dispatch_history`); knowledge boundary (`scope_status`, `known_objects`/`unknown_objects`); output (`final_report`, `email_draft`).

### LLM access (`llm_router.py`)

Prefer going through the AI Gateway (`get_ai_gateway().get_llm(role)`), which itself delegates to:
```python
llm = LLMRouter.get("intake")   # classification / JSON parsing
llm = LLMRouter.get("expert")   # deep analysis / generation
embeddings = LLMRouter.get_embedding_model()
```
Model provider/name come from `config.yaml` (primary) or `.env` (`LLM_*` vars, fallback). Edit `config.yaml` and call `POST /model-router/reload` to switch models without restarting. Default local models (Ollama): `hermes3:8b` (intake), `qwen2.5:7b` (expert), `bge-m3` (embedding).

### Knowledge Base

Embedded ChromaDB with three collections — `business_collection` (business docs + generated workflow docs), `technical_collection` (generated module/API/DB/architecture docs), `source_code_collection` (raw code chunks, legacy). All KB **paths** are resolved exclusively through `kb_config.py` (single source of truth — every path function re-reads `os.environ` at call time, never frozen at import); no other module should call `os.getenv()` for a KB path directly.

KB **building is a standalone, offline step** — run `python kb_builder.py` to (re)build. It writes to an isolated `<live>_build/` directory, then `kb_registry.py` (`KBRegistry`) publishes it to the live path and archives the previous version under `<live>_archive/YYYYMMDD_HHMMSS/` for rollback. `app.py` no longer builds the KB on startup — it only runs a background self-check (`KBRegistry.validate_startup()` + `kb_consistency.py::log_startup_check()`) and logs warnings.

Query the KB from agent code via the typed retrieval policy, not ChromaDB directly:
```python
from agents.kb_retrieval_policy import search_collection
results = search_collection("business_collection", query, n=3, caller="Technical_Analyst")
```
`agents/knowledge_retrieval.py` builds a single deduplicated multi-query `RetrievalPlan` per investigation (`build_retrieval_plan` / `execute_retrieval_plan`) rather than each node querying ad hoc.

`kb_generator.py` (documentation-first generator: classify source files → LLM/static-topology docs → `SemanticMarkdownChunker` → embed) still exists and its `/kb-generator/*` endpoints work, but it is no longer the primary KB build path — see `kb_builder.py` above.

### Automated ingestion (`data_pipeline.py`)

APScheduler (5-min scan) + Watchdog (FS events) → incremental upsert into ChromaDB. Files tracked via SQLite hash store. Trigger via `POST /pipeline/trigger`. The standalone `ingestion_graph` (`graphs.py`) exposes the same prepare→ingest flow as a LangGraph for Studio testing.

### Semantic cache (`semantic_cache.py`)

SQLite-backed cosine-similarity cache (threshold 0.95, TTL 1h) in front of the USER_CHAT pipeline; invalidated when the KB is updated.

### Workspace file watcher (`workspace_manager.py`)

Watches `WORK_DIR/mail_in/` for incoming `.json`/`.txt` email files, runs the full ADMIN_EMAIL pipeline, writes results to `WORK_DIR/mail_out/`.

### Evaluation framework (`agents/evaluation_framework.py`, `evaluation_store.py`, `api/v1/evaluation_api.py`)

Scores completed investigations (`evaluate_investigation`) and persists results for continuous-improvement tracking, separate from the in-pipeline `Global_Reviewer` quality gate.

## Key constants in `agents/admin_subgraph.py`

```python
MAX_COORDINATOR_ITERATIONS = 2   # retry cap: Root_Cause_Analyzer verification failure retries Technical_Analyst; Global_Reviewer retry_target likewise capped at 1 retry per agent
PASS_SCORE                 = 70  # informational Global_Reviewer score floor
```

## Observability

- **LangSmith**: `@traceable` on every node — enable with `LANGCHAIN_TRACING_V2=true` in `.env`.
- **Local traces**: SQLite `traces.db`, view at `GET /observability/traces`.
- **Workflow SSE**: `GET /workflow/events/{run_id}`.

## Environment setup

Copy `.env.example` to `.env`. Minimum for local Ollama:
```
OLLAMA_API_BASE=http://localhost:11434
```
For cloud providers, add the corresponding `*_API_KEY`. Ollama models `hermes3:8b`, `qwen2.5:7b`, and `bge-m3` must be pulled before first run. `AI_MODE` (`LOCAL`/`REMOTE`) selects the AI Gateway implementation — see Architecture above.
