"""
core/ai_gateway/factory.py — Gateway factory.

Single decision point: LocalAIGateway vs RemoteAIGateway.

Startup (app.py lifespan) calls exactly once:
    gw = create_gateway()
    set_ai_gateway(gw)

No other module creates a gateway directly.
"""

from __future__ import annotations

import logging

from core.ai_gateway.interface import AIGateway

logger = logging.getLogger("ai_gateway.factory")


def create_gateway() -> AIGateway:
    """
    Instantiate the AIGateway chosen by AI_MODE.

    AI_MODE=LOCAL  (default) → LocalAIGateway  (LLMRouter + ChromaDB in-process)
    AI_MODE=REMOTE           → RemoteAIGateway (HTTP → AI Platform)

    Reads AI_MODE and AI_PLATFORM_URL from core.ai_gateway.settings
    (which reads from os.environ / .env at import time).
    """
    from core.ai_gateway.settings import AI_MODE, AI_PLATFORM_URL

    if AI_MODE == "REMOTE":
        from core.ai_gateway.remote_gateway import RemoteAIGateway
        logger.info("AI_MODE=REMOTE — RemoteAIGateway → %s", AI_PLATFORM_URL)
        return RemoteAIGateway(base_url=AI_PLATFORM_URL)

    logger.info("AI_MODE=LOCAL — LocalAIGateway (in-process)")
    from core.ai_gateway.local_gateway import LocalAIGateway
    return LocalAIGateway()
