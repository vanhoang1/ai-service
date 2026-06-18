"""
dashboard_test/services/ai_client.py — AI Service API calls (chat, workspace, model config).

All functions return safe results (never raise). Errors are returned as dicts
with an "_error" key so callers can display appropriate messages.
"""
from __future__ import annotations

from typing import Generator

from dashboard_test.services.api_client import get_client, R


def submit_email(body: str, subject: str, sender: str, priority: str) -> dict:
    """
    POST /workspace/submit — submit email directly for immediate processing.
    Returns {"run_id": ..., ...} on success or {"_error": "..."} on failure.
    """
    return get_client().post(
        R.WORKSPACE_SUBMIT,
        body={"body": body, "subject": subject, "from": sender, "priority": priority},
        timeout=15,
    )


def stream_chat(message: str) -> Generator[str, None, None]:
    """
    POST /api/v1/chat — SSE stream. Yields text chunks as they arrive.
    Caller iterates: for chunk in stream_chat(msg): ...
    """
    try:
        resp = get_client().stream(R.CHAT, body={"message": message}, timeout=120)
        if not resp.ok:
            yield f"__error__:HTTP {resp.status_code}"
            return

        import json as _json
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace")
            if line.startswith("data: "):
                try:
                    event = _json.loads(line[6:])
                    if event.get("type") == "response":
                        yield event.get("text", "")
                    elif event.get("type") == "done":
                        return
                except Exception:
                    pass
    except Exception as exc:
        yield f"__error__:{exc}"


def get_llm_config() -> dict:
    """GET /api/v1/health → extract llm_config section. Returns {} on error."""
    data = get_client().get(R.HEALTH, timeout=3)
    return data.get("llm_config", {}) if "_error" not in data else {}


def reload_model_config() -> dict:
    """POST /model-router/reload → reload LLM config without restart."""
    return get_client().post(R.MODEL_RELOAD, timeout=5)
