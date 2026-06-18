# =============================================================================
# Gift-Shop AI Service — Dockerfile
#
# Build:
#   docker build -t gift-shop-ai-service .
#
# Run (standalone):
#   docker run -p 8000:8000 --env-file .env gift-shop-ai-service
#
# Run (with docker-compose):
#   docker-compose up ai-service
# =============================================================================

FROM python:3.11-slim

LABEL maintainer="gift-shop-team"
LABEL description="Gift-Shop AI Service — Multi-Agent LangGraph Backend"

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies (cached layer) ───────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application source ───────────────────────────────────────────────────
COPY . .

# ── ChromaDB persistent storage ───────────────────────────────────────────────
RUN mkdir -p /app/chroma_db /work/mail_in /work/mail_out /work/docs

VOLUME ["/app/chroma_db", "/work"]

# ── Environment defaults (overridden by .env or docker-compose) ───────────────
ENV AI_HOST=0.0.0.0
ENV AI_PORT=8000
ENV AI_RELOAD=false
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

# ── Health check ──────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# ── Entrypoint ────────────────────────────────────────────────────────────────
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
