"""
core/ai_gateway/ — AI Gateway package.

Public API (everything business logic imports):
    from core.ai_gateway import get_ai_gateway, set_ai_gateway, AIGateway

Usage in agents / API routes:
    from core.ai_gateway import get_ai_gateway

    llm     = get_ai_gateway().get_llm("expert")
    text    = get_ai_gateway().chat(messages, "expert")
    results = get_ai_gateway().retrieve(query, "business_collection")
    config  = get_ai_gateway().get_active_config()
    health  = get_ai_gateway().health()

Switching to remote AI Platform (no business code changes):
    # .env
    AI_MODE=REMOTE
    AI_PLATFORM_URL=http://ai-platform.internal:9000

    # app.py startup
    from core.ai_gateway.factory import create_gateway
    set_ai_gateway(create_gateway())   # picks LocalAIGateway or RemoteAIGateway
"""

from __future__ import annotations

import threading
from typing import Optional

from core.ai_gateway.interface import AIGateway

__all__ = [
    "AIGateway",
    "LocalAIGateway",
    "RemoteAIGateway",
    "get_ai_gateway",
    "set_ai_gateway",
    "create_gateway",
]

# ── Singleton management ───────────────────────────────────────────────────────

_gateway:      Optional[AIGateway] = None
_gateway_lock: threading.Lock      = threading.Lock()


def get_ai_gateway() -> AIGateway:
    """
    Return the module-level AIGateway singleton.

    Thread-safe: uses double-checked locking.
    Default implementation: LocalAIGateway (wraps existing LLMRouter + KB).
    """
    global _gateway
    if _gateway is None:
        with _gateway_lock:
            if _gateway is None:
                from core.ai_gateway.local_gateway import LocalAIGateway
                _gateway = LocalAIGateway()
    return _gateway


def set_ai_gateway(gateway: AIGateway) -> None:
    """
    Replace the singleton gateway (for testing, dependency injection, Phase 2).

    Call this once at startup before any agent imports get_ai_gateway().
    """
    global _gateway
    with _gateway_lock:
        _gateway = gateway


# Re-export concrete implementations and factory
from core.ai_gateway.local_gateway   import LocalAIGateway    # noqa: E402
from core.ai_gateway.remote_gateway  import RemoteAIGateway   # noqa: E402
from core.ai_gateway.factory         import create_gateway     # noqa: E402
