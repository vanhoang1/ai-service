"""
api/v1/rag.py — RAG search endpoint (versioned).

POST /api/v1/rag/search
  Truy vấn semantic trực tiếp vào ChromaDB (không qua LangGraph pipeline).
  Phù hợp cho: UI search bar, debug tool, standalone KB lookup.

Input JSON:
  {
    "query":      "Cách đóng ca làm việc",
    "collection": "business_collection | source_code_collection | all",
    "top_k":      3
  }

Output JSON:
  {
    "query":   "...",
    "results": [
      {
        "collection": "business_collection",
        "rank":        1,
        "score":       0.87,
        "content":     "...",
        "metadata":    {...}
      },
      ...
    ],
    "total": 3
  }
"""

import logging
import os

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger("api.v1.rag")

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])

_VALID_COLLECTIONS = {"business_collection", "source_code_collection", "all"}


class RAGSearchRequest(BaseModel):
    query: str
    collection: str = "all"
    top_k: int = 3


class RAGSearchResponse(BaseModel):
    query: str
    results: list[dict]
    total: int


@router.post("/search", response_model=RAGSearchResponse, summary="Tìm kiếm RAG (semantic search)")
async def rag_search(req: RAGSearchRequest):
    """
    Tìm kiếm ngữ nghĩa trong Knowledge Base (ChromaDB).

    collection:
      - "business_collection"   : tài liệu nghiệp vụ (.txt, .md, .pdf)
      - "source_code_collection": mã nguồn (.py, .js, .ts, .sql)
      - "all"                   : tìm cả hai, merge kết quả theo score
    """
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Query không được để trống")

    collection = req.collection.strip().lower()
    if collection not in _VALID_COLLECTIONS:
        raise HTTPException(
            status_code=422,
            detail=f"collection phải là một trong: {sorted(_VALID_COLLECTIONS)}",
        )

    top_k = max(1, min(req.top_k, 20))

    from vector_store import LocalKnowledgeBase, BUSINESS_COLLECTION, CODE_COLLECTION

    base_url = (
        os.getenv("OLLAMA_API_BASE")
        or os.getenv("OLLAMA_BASE_URL")
        or "http://localhost:11434"
    )
    embedding_model = os.getenv("LLM_EMBEDDING_MODEL", "bge-m3")

    try:
        kb = LocalKnowledgeBase(
            embedding_model=embedding_model,
            ollama_base_url=base_url,
        )
    except Exception as exc:
        logger.error("LocalKnowledgeBase init failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"ChromaDB không khả dụng: {exc}")

    results: list[dict] = []

    if collection in ("business_collection", "all"):
        try:
            hits = kb.query_knowledge(BUSINESS_COLLECTION, query, top_k=top_k)
            for hit in hits:
                results.append({"collection": BUSINESS_COLLECTION, **hit})
        except Exception as exc:
            logger.warning("business_collection query error: %s", exc)

    if collection in ("source_code_collection", "all"):
        try:
            hits = kb.query_knowledge(CODE_COLLECTION, query, top_k=top_k)
            for hit in hits:
                results.append({"collection": CODE_COLLECTION, **hit})
        except Exception as exc:
            logger.warning("source_code_collection query error: %s", exc)

    # Sort by score desc, re-rank
    results.sort(key=lambda x: x.get("score", 0), reverse=True)
    if collection == "all":
        results = results[:top_k]
    for i, r in enumerate(results, start=1):
        r["rank"] = i

    return RAGSearchResponse(query=query, results=results, total=len(results))
