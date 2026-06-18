"""
api/v1/excel.py — Excel Upload & Ingest endpoint.

POST /api/v1/excel/upload
  Nhận file .xlsx hoặc .xls, xử lý bằng excel_processor,
  lưu vào business_collection trong ChromaDB.

Form fields:
  file       : UploadFile (.xlsx/.xls)
  collection : str = "business"  (chỉ business hiện tại)

Response:
  {
    "success":        true,
    "file_name":      "...",
    "total_sheets":   4,
    "total_chunks":   47,
    "sheets": [
      {
        "sheet_name":    "Danh sách sản phẩm",
        "document_type": "data_table",
        "rows_processed": 120,
        "chunks_created": 8,
        "shapes_found":   0,
        "warnings":       []
      },
      ...
    ],
    "processing_time_ms": 1234
  }
"""

import logging
import os
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel

logger = logging.getLogger("api.v1.excel")

router = APIRouter(prefix="/api/v1/excel", tags=["excel"])

_ALLOWED_EXTS  = {".xlsx", ".xls"}
_MAX_FILE_SIZE = 50 * 1024 * 1024   # 50 MB


class SheetResultOut(BaseModel):
    sheet_name:     str
    document_type:  str
    rows_processed: int
    chunks_created: int
    shapes_found:   int
    warnings:       list[str]


class ExcelUploadResponse(BaseModel):
    success:            bool
    file_name:          str
    total_sheets:       int
    total_chunks:       int
    sheets:             list[SheetResultOut]
    processing_time_ms: int
    error:              str | None = None


@router.post(
    "/upload",
    response_model=ExcelUploadResponse,
    summary="Upload và ingest file Excel vào Knowledge Base",
)
async def upload_excel(
    file: UploadFile = File(..., description="File .xlsx hoặc .xls"),
    collection: str  = Form("business", description="Collection đích (hiện chỉ hỗ trợ 'business')"),
):
    """
    Xử lý file Excel và lưu vào ChromaDB business_collection.

    Pipeline:
      upload → lưu temp file → excel_processor → LocalKnowledgeBase → ChromaDB

    Mỗi sheet được phân tích độc lập:
      - data_table  : mỗi dòng → mô tả ngôn ngữ tự nhiên
      - report      : trích xuất KPI + tóm tắt
      - process     : mô tả quy trình dạng văn bản
      - config      : key-value pairs
      - guide       : hướng dẫn theo đoạn
      - other       : thu thập toàn bộ text
    """
    start_ms = time.monotonic()

    # ── Validate ──────────────────────────────────────────────────────────────
    filename = file.filename or "upload.xlsx"
    ext      = Path(filename).suffix.lower()

    if ext not in _ALLOWED_EXTS:
        raise HTTPException(
            status_code=422,
            detail=f"Chỉ chấp nhận file .xlsx hoặc .xls (nhận được: {ext})",
        )

    if collection not in ("business",):
        raise HTTPException(status_code=422, detail="collection phải là 'business'")

    # ── Read file bytes ───────────────────────────────────────────────────────
    content_bytes = await file.read()
    file_size     = len(content_bytes)
    logger.info("Nhận file: %s  size=%d bytes", filename, file_size)

    if file_size == 0:
        raise HTTPException(status_code=422, detail="File rỗng")
    if file_size > _MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File quá lớn ({file_size // 1024 // 1024} MB). Tối đa 50 MB.",
        )

    # ── Save to temp file ─────────────────────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(content_bytes)
        tmp_path = Path(tmp.name)

    try:
        # ── Process Excel ─────────────────────────────────────────────────────
        from excel_processor import process_excel
        try:
            wb_result = process_excel(tmp_path)
        except Exception as exc:
            logger.error("process_excel thất bại [%s]: %s", filename, exc, exc_info=True)
            elapsed = int((time.monotonic() - start_ms) * 1000)
            return ExcelUploadResponse(
                success=False,
                file_name=filename,
                total_sheets=0,
                total_chunks=0,
                sheets=[],
                processing_time_ms=elapsed,
                error=str(exc),
            )

        if not wb_result.documents:
            elapsed = int((time.monotonic() - start_ms) * 1000)
            return ExcelUploadResponse(
                success=False,
                file_name=filename,
                total_sheets=wb_result.total_sheets,
                total_chunks=0,
                sheets=[
                    SheetResultOut(
                        sheet_name=s.sheet_name,
                        document_type=s.document_type,
                        rows_processed=s.rows_processed,
                        chunks_created=s.chunks_created,
                        shapes_found=s.shapes_found,
                        warnings=s.warnings,
                    )
                    for s in wb_result.sheets
                ],
                processing_time_ms=elapsed,
                error="Không tạo được document nào từ file này",
            )

        # ── Xóa chunks cũ (nếu cùng tên file đã tồn tại) ────────────────────
        from vector_store import LocalKnowledgeBase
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

        # Xóa các chunk cũ có cùng source file_name (dùng metadata filter)
        try:
            store  = kb._get_business_store
            coll   = store._collection
            old_ids_result = coll.get(where={"file_name": filename}, include=[])
            old_ids = old_ids_result.get("ids", [])
            if old_ids:
                coll.delete(ids=old_ids)
                logger.info("Đã xóa %d chunks cũ của '%s'", len(old_ids), filename)
        except Exception as exc:
            logger.warning("Không xóa được chunks cũ: %s", exc)

        # ── Ingest vào ChromaDB ───────────────────────────────────────────────
        saved = kb.ingest_excel_documents(wb_result.documents)
        logger.info("Đã lưu %d documents của '%s' vào ChromaDB", saved, filename)

        # ── Clear semantic cache ───────────────────────────────────────────────
        try:
            from semantic_cache import get_semantic_cache
            cache = get_semantic_cache()
            for cat in ("general", "database"):
                deleted = cache.clear_by_category(cat)
                if deleted:
                    logger.info("[CACHE EVICT] Excel ingest → cleared %d '%s' cache entries",
                                deleted, cat)
        except Exception as exc:
            logger.debug("Cache evict error: %s", exc)

    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    elapsed = int((time.monotonic() - start_ms) * 1000)
    logger.info(
        "Excel upload done: %s  sheets=%d  chunks=%d  time=%dms",
        filename, wb_result.total_sheets, wb_result.total_chunks, elapsed,
    )

    return ExcelUploadResponse(
        success=True,
        file_name=filename,
        total_sheets=wb_result.total_sheets,
        total_chunks=wb_result.total_chunks,
        sheets=[
            SheetResultOut(
                sheet_name=s.sheet_name,
                document_type=s.document_type,
                rows_processed=s.rows_processed,
                chunks_created=s.chunks_created,
                shapes_found=s.shapes_found,
                warnings=s.warnings,
            )
            for s in wb_result.sheets
        ],
        processing_time_ms=elapsed,
    )


@router.get("/supported-types", summary="Danh sách loại nội dung sheet được hỗ trợ")
async def supported_sheet_types():
    """Trả về danh sách document_type mà excel_processor có thể nhận dạng."""
    return {
        "sheet_types": [
            {
                "type":        "data_table",
                "description": "Bảng dữ liệu — mỗi dòng được chuyển thành mô tả ngôn ngữ tự nhiên",
                "detection":   "Tên sheet chứa: 'danh sách', 'list', 'catalog', 'sản phẩm' "
                               "hoặc hàng đầu là header, nhiều dòng dữ liệu đều",
            },
            {
                "type":        "report",
                "description": "Báo cáo — trích xuất KPI, số liệu, tóm tắt nội dung",
                "detection":   "Tên sheet chứa: 'báo cáo', 'report', 'tổng kết' "
                               "hoặc có nhiều ô merged",
            },
            {
                "type":        "process",
                "description": "Quy trình nghiệp vụ — bước, điều kiện, nhánh xử lý",
                "detection":   "Tên sheet chứa: 'quy trình', 'flow', 'bước' "
                               "hoặc có mũi tên (→), số thứ tự Bước N",
            },
            {
                "type":        "config",
                "description": "Cấu hình hệ thống — cặp tham số key-value",
                "detection":   "Tên sheet chứa: 'cấu hình', 'config' "
                               "hoặc >70% dòng có đúng 2 giá trị",
            },
            {
                "type":        "guide",
                "description": "Hướng dẫn sử dụng — chia theo đoạn có ngữ cảnh đầy đủ",
                "detection":   "Tên sheet chứa: 'hướng dẫn', 'guide', 'manual'",
            },
            {
                "type":        "other",
                "description": "Không xác định — thu thập toàn bộ text, chia chunk",
                "detection":   "Fallback khi không khớp loại nào ở trên",
            },
        ]
    }
