"""
api/v1/router.py — Assembles all /api/v1/* routers into one APIRouter.

Imported by app.py:
    from api.v1.router import v1_router
    app.include_router(v1_router)
"""

from fastapi import APIRouter

from api.v1.health          import router as health_router
from api.v1.chat            import router as chat_router
from api.v1.email           import router as email_router
from api.v1.rag             import router as rag_router
from api.v1.excel           import router as excel_router
from api.v1.images          import router as images_router
from api.v1.investigation   import router as investigation_router
from api.v1.kb              import router as kb_router
from api.v1.catalog         import router as catalog_router
from api.v1.testing         import router as testing_router
from api.v1.evaluation_api  import router as evaluation_router

v1_router = APIRouter()
v1_router.include_router(health_router)
v1_router.include_router(chat_router)
v1_router.include_router(email_router)
v1_router.include_router(rag_router)
v1_router.include_router(excel_router)
v1_router.include_router(images_router)
v1_router.include_router(investigation_router)
v1_router.include_router(kb_router)
v1_router.include_router(catalog_router)
v1_router.include_router(testing_router)
v1_router.include_router(evaluation_router)

__all__ = ["v1_router"]
