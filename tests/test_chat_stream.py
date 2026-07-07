"""
tests/test_chat_stream.py — Regression test for the /api/v1/chat SSE stream.

Covers the bug where orchestrator_graph.astream() was called without
subgraphs=True, so "classified"/"response" events (keyed off inner node
names like Request_Intake / Guardrails_Response, which only exist inside
the compiled user_subgraph) were never emitted to the client.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _build_test_app(monkeypatch, fake_astream):
    """Mount only the chat router on a fresh FastAPI app, with all of
    event_stream()'s collaborators stubbed so the test exercises just the
    orchestrator_graph.astream() chunk-processing logic under test."""
    import orchestrator
    import semantic_cache
    import observability
    import core.ai_gateway as ai_gateway

    monkeypatch.setattr(orchestrator, "orchestrator_graph", SimpleNamespace(astream=fake_astream))

    fake_cache = SimpleNamespace(lookup=lambda question: None, store=lambda **kw: None)
    monkeypatch.setattr(semantic_cache, "get_semantic_cache", lambda: fake_cache)

    fake_trace_ctx = SimpleNamespace(
        mark_cache=lambda **kw: None,
        mark_classified=lambda *a, **kw: None,
        finish=lambda **kw: None,
    )
    fake_tracer = SimpleNamespace(start_trace=lambda question: fake_trace_ctx)
    monkeypatch.setattr(observability, "get_tracer", lambda: fake_tracer)
    monkeypatch.setattr(observability, "set_current_trace", lambda ctx: None)

    fake_gateway = SimpleNamespace(get_active_config=lambda: {"intake": {"model": "test-model"}})
    monkeypatch.setattr(ai_gateway, "get_ai_gateway", lambda: fake_gateway)

    from api.v1.chat import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _parse_sse_events(body: str) -> list[dict]:
    events = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


class TestChatStreamSubgraphs:
    def test_astream_called_with_subgraphs_true(self, monkeypatch):
        """Regression guard: without subgraphs=True, inner node updates
        (Request_Intake, Guardrails_Response, ...) never surface."""
        captured_kwargs = {}

        async def fake_astream(state_input, **kwargs):
            captured_kwargs.update(kwargs)
            return
            yield  # pragma: no cover - makes this an async generator

        client = _build_test_app(monkeypatch, fake_astream)
        client.post("/api/v1/chat", json={"message": "Xin chào"})

        assert captured_kwargs.get("subgraphs") is True
        assert captured_kwargs.get("stream_mode") == "updates"

    def test_classified_and_response_events_emitted(self, monkeypatch):
        """Simulates the real subgraphs=True shape: (ns, chunk) tuples where
        inner node updates carry a namespace tuple and bare node-name keys."""

        async def fake_astream(state_input, **kwargs):
            yield (), {"Request_Classifier": {}}
            yield ("user_subgraph:abc",), {
                "Request_Intake": {"category": "general", "search_keywords": ["ca", "làm việc"]}
            }
            yield ("user_subgraph:abc",), {
                "Guardrails_Response": {
                    "final_response": "Test response text",
                    "category": "general",
                    "search_keywords": ["ca", "làm việc"],
                    "metadata": {"foo": "bar"},
                }
            }
            # Trailing top-level aggregate chunk — must be silently ignored.
            yield (), {"user_subgraph": {"final_response": "should be ignored"}}

        client = _build_test_app(monkeypatch, fake_astream)
        resp = client.post("/api/v1/chat", json={"message": "Làm thế nào để mở ca làm việc?"})

        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        types = [e["type"] for e in events]

        assert "classified" in types
        assert "response" in types
        assert types[-1] == "done"
        assert types.index("classified") < types.index("response") < types.index("done")

        classified = next(e for e in events if e["type"] == "classified")
        assert classified["category"] == "general"
        assert classified["keywords"] == ["ca", "làm việc"]

        response = next(e for e in events if e["type"] == "response")
        assert response["text"] == "Test response text"
        assert response["metadata"] == {"foo": "bar"}

        # Only one "response" event — the trailing aggregate chunk must not emit a second.
        assert types.count("response") == 1

    def test_empty_message_short_circuits(self, monkeypatch):
        async def fake_astream(state_input, **kwargs):
            return
            yield  # pragma: no cover

        client = _build_test_app(monkeypatch, fake_astream)
        resp = client.post("/api/v1/chat", json={"message": "   "})

        events = _parse_sse_events(resp.text)
        types = [e["type"] for e in events]
        assert types == ["error", "done"]
