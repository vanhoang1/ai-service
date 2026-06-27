"""
core/ai_gateway/settings.py — AI Gateway runtime configuration.

Read from environment (.env):
    AI_MODE         = LOCAL | REMOTE   (default: LOCAL)
    AI_PLATFORM_URL = http://host:port (default: http://localhost:9000)

Used exclusively by factory.py — no other module imports this file.
"""

from __future__ import annotations

import os

AI_MODE:         str = os.getenv("AI_MODE", "LOCAL").strip().upper()
AI_PLATFORM_URL: str = os.getenv("AI_PLATFORM_URL", "http://localhost:9000").rstrip("/")
