"""
api/v1/images.py — Flowchart Image Analysis Endpoints

POST /api/v1/images/analyze   Upload ảnh flowchart → phân tích → lưu ChromaDB
POST /api/v1/images/query     Tìm kiếm semantic trong flowchart_collection
GET  /api/v1/images/stats     Thống kê collection
DELETE /api/v1/images/source  Xóa tất cả docs của một source_file
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("api.images")

router = APIRouter(prefix="/api/v1/images", tags=["images"])

# Kích thước tối đa upload: 10 MB
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_SUPPORTED_MIME   = {
    "image/png", "image/jpeg", "image/jpg",
    "image/bmp", "image/gif", "image/webp",
}
_SUPPORTED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}

# =============================================================================
# REQUEST / RESPONSE MODELS
# =============================================================================

class ImageQueryRequest(BaseModel):
    query:       str            = Field(..., min_length=1, max_length=500, description="Câu hỏi về quy trình")
    top_k:       int            = Field(5, ge=1, le=20, description="Số kết quả tối đa")
    source_file: Optional[str]  = Field(None, description="Lọc theo tên file Excel gốc")
    chunk_type:  Optional[str]  = Field(None, description="Lọc loại chunk: overview | steps | logic")


class QueryResultItem(BaseModel):
    rank:         int
    score:        float
    content:      str
    source_file:  str
    sheet_name:   str
    flow_summary: str
    chunk_type:   str
    has_issues:   str
    processed_at: str
    metadata:     dict


class ImageQueryResponse(BaseModel):
    query:        str
    results:      list[QueryResultItem]
    total_found:  int


class AnalyzeResponse(BaseModel):
    success:            bool
    document_id:        str
    chunks_stored:      int
    processing_time_ms: int
    flow_summary:       str
    step_count:         int
    connection_count:   int
    has_issues:         bool
    error:              Optional[str] = None


class StatsResponse(BaseModel):
    collection:     str
    document_count: int
    source_files:   list[str]


class DeleteResponse(BaseModel):
    source_file:   str
    deleted_count: int


# =============================================================================
# HELPERS
# =============================================================================

def _validate_upload(file: UploadFile) -> None:
    """Kiểm tra MIME type và extension của upload."""
    if file.content_type and file.content_type not in _SUPPORTED_MIME:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Content-Type không hỗ trợ: {file.content_type}. "
                   f"Hỗ trợ: {', '.join(sorted(_SUPPORTED_MIME))}",
        )
    ext = Path(file.filename or "").suffix.lower()
    if ext and ext not in _SUPPORTED_EXT:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Định dạng file không hỗ trợ: '{ext}'. "
                   f"Hỗ trợ: {', '.join(sorted(_SUPPORTED_EXT))}",
        )


# =============================================================================
# ENDPOINTS
# =============================================================================

@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Phân tích ảnh flowchart và lưu vào Knowledge Base",
    description=(
        "Upload một ảnh sơ đồ/flowchart.\n\n"
        "Pipeline:\n"
        "1. Validate + preprocess ảnh (resize nếu cần)\n"
        "2. Phân tích bằng llama3.2-vision qua Ollama\n"
        "3. Lưu 3 chunks vào ChromaDB `flowchart_collection`\n\n"
        "Nếu ảnh này đã xử lý trước đó (cùng source_file + sheet_name), "
        "chunks cũ sẽ bị thay thế (upsert)."
    ),
)
async def analyze_image(
    file:        UploadFile             = File(..., description="File ảnh PNG/JPG"),
    source_file: str                    = Form("", description="Tên file Excel gốc, vd: process.xlsx"),
    sheet_name:  str                    = Form("Sheet1", description="Tên sheet chứa flowchart"),
    ollama_host: Optional[str]          = Form(None, description="Override URL Ollama, vd: http://localhost:11434"),
) -> AnalyzeResponse:
    _validate_upload(file)

    # Đọc bytes
    raw = await file.read()
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File quá lớn: {len(raw) // 1024 // 1024} MB (tối đa 10 MB)",
        )
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File rỗng",
        )

    # Normalize source_file
    original_name = source_file.strip() or (
        Path(file.filename or "unknown").stem
    )
    sheet = sheet_name.strip() or "Sheet1"

    # Ghi temp file để dùng preprocess_image() với Pillow
    suffix = Path(file.filename or ".png").suffix.lower() or ".png"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Không ghi được temp file: {exc}",
        )

    try:
        from image_processor import process_flowchart_image

        result = process_flowchart_image(
            image_path=tmp_path,
            source_file=original_name,
            sheet_name=sheet,
            ollama_host=ollama_host or None,
        )
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"image_processor không khả dụng: {exc}",
        )
    except Exception as exc:
        logger.exception("analyze_image pipeline error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass

    # Xây response
    analysis = result.analysis
    step_count  = len(analysis.steps)       if analysis else 0
    conn_count  = len(analysis.connections) if analysis else 0
    has_issues  = any(
        "⚠" in r or "issue" in r.lower() or "missing" in r.lower()
        for r in (analysis.logic_review if analysis else [])
    )
    summary = (analysis.flow_summary if analysis else "") or ""

    if not result.success:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=result.error or "Pipeline thất bại không rõ nguyên nhân",
        )

    return AnalyzeResponse(
        success=result.success,
        document_id=result.document_id,
        chunks_stored=result.chunks_stored,
        processing_time_ms=result.processing_time_ms,
        flow_summary=summary,
        step_count=step_count,
        connection_count=conn_count,
        has_issues=has_issues,
        error=result.error,
    )


@router.post(
    "/query",
    response_model=ImageQueryResponse,
    summary="Tìm kiếm flowchart bằng vector similarity",
)
async def query_images(body: ImageQueryRequest) -> ImageQueryResponse:
    try:
        from image_processor import query_flowcharts
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"image_processor không khả dụng: {exc}",
        )

    raw = query_flowcharts(
        query=body.query,
        top_k=body.top_k,
        source_file=body.source_file,
        chunk_type=body.chunk_type,
    )

    items = [
        QueryResultItem(
            rank=r["rank"],
            score=r["score"],
            content=r["content"],
            source_file=r["source_file"],
            sheet_name=r["sheet_name"],
            flow_summary=r["flow_summary"],
            chunk_type=r["chunk_type"],
            has_issues=r["has_issues"],
            processed_at=r["processed_at"],
            metadata=r["metadata"],
        )
        for r in raw
    ]

    return ImageQueryResponse(
        query=body.query,
        results=items,
        total_found=len(items),
    )


@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Thống kê flowchart_collection",
)
async def get_stats() -> StatsResponse:
    try:
        from image_processor import get_flowchart_kb
        stats = get_flowchart_kb().get_stats()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    return StatsResponse(
        collection=stats.get("collection", "flowchart_collection"),
        document_count=stats.get("document_count", 0),
        source_files=stats.get("source_files", []),
    )


@router.delete(
    "/source",
    response_model=DeleteResponse,
    summary="Xóa tất cả flowchart docs của một source_file",
    description="Xóa toàn bộ phân tích flowchart đã lưu cho một file Excel.",
)
async def delete_source(source_file: str) -> DeleteResponse:
    if not source_file.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="source_file không được rỗng",
        )
    try:
        from image_processor import get_flowchart_kb
        deleted = get_flowchart_kb().delete_by_source_file(source_file.strip())
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    return DeleteResponse(source_file=source_file, deleted_count=deleted)
