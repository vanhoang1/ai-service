"""
api/v1/investigation.py — Investigation Report & DB endpoints.

GET  /api/v1/investigation/report             → REPORT dict từ investigation_data.py
GET  /api/v1/investigation/list               → danh sách investigations từ SQLite
GET  /api/v1/investigation/stats              → thống kê tổng hợp
GET  /api/v1/investigation/human-review/list  → danh sách mail_out files có human_review_package
GET  /api/v1/investigation/human-review/{fn}  → human_review_package từ mail_out file
GET  /api/v1/investigation/{inv_id}           → chi tiết investigation theo ID

Các endpoint này cho phép Dashboard và các client bên ngoài
đọc dữ liệu investigation CHỈ qua HTTP — không được import nội bộ.
"""

import json
import logging
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException

logger = logging.getLogger("api.v1.investigation")

router = APIRouter(prefix="/api/v1/investigation", tags=["investigation"])

# mail_out directory (mirrors workspace_manager.py)
_WORK_DIR  = Path(os.getenv("WORK_DIR", r"D:\Work"))
_MAIL_OUT  = _WORK_DIR / "mail_out"


# =============================================================================
# GET /api/v1/investigation/report
# Serve investigation_data.REPORT as JSON
# =============================================================================

@router.get("/report", summary="Lấy Investigation Report (từ investigation_data.py)")
def get_investigation_report():
    """
    Trả về REPORT dict từ investigation_data.py.
    Dashboard dùng endpoint này để tránh import nội bộ.
    """
    try:
        from investigation_data import REPORT
        return REPORT
    except ImportError as exc:
        logger.error("investigation_data.py không tồn tại: %s", exc)
        raise HTTPException(status_code=503, detail="investigation_data.py chưa được cấu hình")
    except Exception as exc:
        logger.exception("Lỗi đọc REPORT: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# GET /api/v1/investigation/stats
# =============================================================================

@router.get("/stats", summary="Thống kê investigation database")
def get_investigation_stats():
    """Trả về stats tổng hợp từ investigation SQLite DB."""
    try:
        from investigation_db import get_stats
        return get_stats()
    except ImportError:
        return {"error": "investigation_db.py chưa được cấu hình", "total": 0}
    except Exception as exc:
        logger.exception("Lỗi đọc stats: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# GET /api/v1/investigation/list
# =============================================================================

@router.get("/list", summary="Danh sách investigations từ SQLite DB")
def list_investigations(limit: int = 50, offset: int = 0):
    """Trả về danh sách investigations, sắp xếp theo created_at mới nhất."""
    try:
        from investigation_db import get_all
        return {"investigations": get_all(limit=limit, offset=offset)}
    except ImportError:
        return {"investigations": [], "note": "investigation_db.py chưa được cấu hình"}
    except Exception as exc:
        logger.exception("Lỗi list investigations: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# GET /api/v1/investigation/{investigation_id}
# =============================================================================

@router.get("/{investigation_id}", summary="Chi tiết investigation theo ID")
def get_investigation(investigation_id: str):
    """Trả về chi tiết một investigation từ SQLite DB theo investigation_id."""
    try:
        from investigation_db import get_by_investigation_id
        record = get_by_investigation_id(investigation_id)
        if not record:
            raise HTTPException(
                status_code=404,
                detail=f"Investigation '{investigation_id}' không tồn tại trong DB"
            )
        return record
    except HTTPException:
        raise
    except ImportError:
        raise HTTPException(status_code=503, detail="investigation_db.py chưa được cấu hình")
    except Exception as exc:
        logger.exception("Lỗi get investigation %s: %s", investigation_id, exc)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# GET /api/v1/investigation/human-review/list
# GET /api/v1/investigation/human-review/{filename}
# =============================================================================

@router.get("/human-review/list", summary="Danh sách mail_out files có human_review_package")
def list_human_reviews(limit: int = 20):
    """
    Trả về danh sách các mail_out JSON files có chứa human_review_package.
    Sắp xếp mới nhất lên đầu.
    """
    if not _MAIL_OUT.exists():
        return {"human_reviews": [], "total": 0}
    results = []
    for f in sorted(_MAIL_OUT.glob("*.json"), reverse=True)[:100]:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if data.get("human_review_package"):
                hrp = data["human_review_package"]
                results.append({
                    "filename":         f.name,
                    "investigation_id": data.get("investigation_id", ""),
                    "email_category":   data.get("classification", {}).get("email_category", ""),
                    "last_review_score": hrp.get("last_review_score", 0),
                    "retry_attempts":    hrp.get("retry_attempts", 0),
                    "unresolved_count":  len(hrp.get("unresolved_questions") or []),
                    "gap_summary":       hrp.get("gap_summary", {}),
                    "processed_at":      data.get("processed_at", ""),
                    "subject":           (data.get("email") or {}).get("subject", ""),
                })
        except Exception:
            continue
        if len(results) >= limit:
            break
    return {"human_reviews": results, "total": len(results)}


@router.get("/human-review/{filename}", summary="human_review_package từ một mail_out file")
def get_human_review(filename: str):
    """
    Trả về human_review_package đầy đủ từ một mail_out JSON file.
    filename: tên file trong mail_out/ (vd: 20260616_123456_email_result.json)
    """
    # Safety: strip any path traversal
    safe_name = Path(filename).name
    file_path = _MAIL_OUT / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File '{safe_name}' không tồn tại trong mail_out/")
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi đọc file: {exc}")

    hrp = data.get("human_review_package")
    if not hrp:
        raise HTTPException(
            status_code=404,
            detail=f"File '{safe_name}' không có human_review_package — investigation này không bị escalate"
        )
    return {
        "filename":           safe_name,
        "investigation_id":   data.get("investigation_id", ""),
        "processed_at":       data.get("processed_at", ""),
        "email":              data.get("email", {}),
        "classification":     data.get("classification", {}),
        "technical_report":   data.get("technical_report", ""),
        "human_review_package": hrp,
    }
