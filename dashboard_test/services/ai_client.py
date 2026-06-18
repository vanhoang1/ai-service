"""
services/ai_client.py — AI Service API calls (chat, workspace, model config).

All functions return safe results (never raise). Errors are returned as dicts
with an "_error" key so callers can display appropriate messages.
"""
from __future__ import annotations

from typing import Generator, Optional

import requests

from dashboard_test.config import AI_API_URL


def submit_email(body: str, subject: str, sender: str, priority: str) -> dict:
    """
    POST /workspace/submit — submit email directly for immediate processing.
    Returns {"run_id": ..., ...} on success or {"_error": "..."} on failure.
    """
    try:
        resp = requests.post(
            f"{AI_API_URL}/workspace/submit",
            json={"body": body, "subject": subject, "from": sender, "priority": priority},
            timeout=15,
        )
        if resp.ok:
            return resp.json()
        return {"_error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
    except requests.exceptions.ConnectionError:
        return {"_error": "connection_refused"}
    except requests.exceptions.Timeout:
        return {"_error": "timeout"}
    except Exception as exc:
        return {"_error": str(exc)}


def stream_chat(message: str) -> Generator[str, None, None]:
    """
    POST /chat — SSE stream. Yields text chunks as they arrive.
    Caller iterates: for chunk in stream_chat(msg): ...
    """
    try:
        resp = requests.post(
            f"{AI_API_URL}/chat",
            json={"message": message},
            timeout=120,
            stream=True,
        )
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
    except requests.exceptions.ConnectionError:
        yield "__error__:connection_refused"
    except Exception as exc:
        yield f"__error__:{exc}"


def get_llm_config() -> dict:
    """
    GET /health → extract llm_config section.
    Returns {} on error.
    """
    try:
        r = requests.get(f"{AI_API_URL}/health", timeout=3)
        if r.ok:
            return r.json().get("llm_config", {})
    except Exception:
        pass
    return {}


def reload_model_config() -> dict:
    """POST /model-router/reload → reload LLM config without restart."""
    try:
        r = requests.post(f"{AI_API_URL}/model-router/reload", timeout=5)
        return r.json() if r.ok else {"_error": f"HTTP {r.status_code}"}
    except Exception as exc:
        return {"_error": str(exc)}
