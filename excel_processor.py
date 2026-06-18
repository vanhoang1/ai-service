"""
excel_processor.py — Excel → Knowledge Base Converter

Đọc toàn bộ workbook Excel, phân tích từng sheet theo loại nội dung,
và sinh ra List[Document] sẵn sàng đưa vào ChromaDB.

Mục tiêu: KHÔNG lưu dữ liệu thô — chỉ lưu ngữ nghĩa nghiệp vụ.

Luồng xử lý:
  load_workbook()
    ├── detect_sheet_type()          heuristic (tên sheet + cấu trúc)
    ├── _process_data_table()        hàng → mô tả ngôn ngữ tự nhiên
    ├── _process_report_sheet()      trích xuất KPI + tóm tắt
    ├── _process_process_sheet()     bước → mô tả quy trình
    ├── _process_config_sheet()      key-value → cặp tham số
    ├── _process_instruction_sheet() danh sách hướng dẫn
    ├── _process_generic_sheet()     fallback — thu thập toàn bộ text
    └── _extract_shapes_text()       shapes/textboxes → text

Yêu cầu: pip install openpyxl
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("excel_processor")

try:
    import openpyxl
    from openpyxl.worksheet.worksheet import Worksheet
    _OPENPYXL_AVAILABLE = True
except ImportError:
    _OPENPYXL_AVAILABLE = False
    logger.warning("openpyxl chưa cài: pip install openpyxl")


# =============================================================================
# CẤU HÌNH
# =============================================================================

ROWS_PER_CHUNK   = 15   # Số dòng dữ liệu mỗi chunk (data_table)
MIN_CONTENT_LEN  = 40   # Độ dài tối thiểu để tạo Document
MIN_DATA_ROWS    = 3    # Tối thiểu 3 dòng để nhận dạng là data_table

# Keywords phát hiện loại sheet
_KW_PROCESS  = frozenset({"quy trình", "process", "flow", "bước", "step", "workflow", "luồng"})
_KW_REPORT   = frozenset({"báo cáo", "report", "summary", "tổng kết", "thống kê", "kết quả", "doanh thu"})
_KW_CONFIG   = frozenset({"cấu hình", "config", "settings", "tham số", "parameter", "thiết lập"})
_KW_CATALOG  = frozenset({"danh sách", "danh mục", "list", "catalog", "sản phẩm", "product",
                           "hàng hóa", "nhân viên", "khách hàng", "customer", "employee"})
_KW_GUIDE    = frozenset({"hướng dẫn", "guide", "instruction", "tutorial", "sử dụng",
                           "manual", "tài liệu", "quy định"})


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class SheetStats:
    sheet_name:    str
    document_type: str
    rows_processed: int        = 0
    chunks_created: int        = 0
    shapes_found:   int        = 0
    warnings:       list[str]  = field(default_factory=list)


@dataclass
class WorkbookResult:
    file_name:    str
    file_path:    str
    total_sheets: int            = 0
    sheets:       list[SheetStats] = field(default_factory=list)
    documents:    list[Document]   = field(default_factory=list)
    total_chunks: int            = 0

    def log_summary(self) -> None:
        logger.info("=== Excel Done: %s ===", self.file_name)
        logger.info("  Sheets  : %d", self.total_sheets)
        logger.info("  Chunks  : %d", self.total_chunks)
        for s in self.sheets:
            warn_tag = f" ⚠ {'; '.join(s.warnings)}" if s.warnings else ""
            logger.info(
                "  %-20s %-15s rows=%d  chunks=%d  shapes=%d%s",
                s.sheet_name[:20], f"[{s.document_type}]",
                s.rows_processed, s.chunks_created, s.shapes_found, warn_tag,
            )


# =============================================================================
# HELPERS
# =============================================================================

def _clean_value(val) -> str:
    """Chuyển giá trị ô thành chuỗi định dạng đẹp."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "Có" if val else "Không"
    if isinstance(val, float):
        if val.is_integer():
            return f"{int(val):,}"
        return f"{val:,.2f}"
    if isinstance(val, int):
        return f"{val:,}"
    return str(val).strip()


def _non_empty_rows(ws: "Worksheet") -> list[tuple]:
    """Trả về danh sách dòng không rỗng hoàn toàn."""
    return [
        row for row in ws.iter_rows(values_only=True)
        if any(v is not None and str(v).strip() for v in row)
    ]


def _count_merged(ws: "Worksheet") -> int:
    try:
        return len(list(ws.merged_cells.ranges))
    except Exception:
        return 0


# =============================================================================
# PHÁT HIỆN LOẠI SHEET
# =============================================================================

def detect_sheet_type(ws: "Worksheet", sheet_name: str) -> str:
    """
    Phân loại loại nội dung sheet:
    data_table | report | process | config | guide | other

    Ưu tiên:
      1. Tên sheet (keyword)
      2. Cấu trúc dữ liệu (heuristic)
    """
    name = sheet_name.lower()

    # ── 1. Keyword từ tên sheet ────────────────────────────────────────────────
    if any(k in name for k in _KW_PROCESS):
        return "process"
    if any(k in name for k in _KW_REPORT):
        return "report"
    if any(k in name for k in _KW_CONFIG):
        return "config"
    if any(k in name for k in _KW_GUIDE):
        return "guide"

    # ── 2. Phân tích cấu trúc ─────────────────────────────────────────────────
    rows = _non_empty_rows(ws)
    if not rows:
        return "other"

    # Tín hiệu quy trình: số, mũi tên, từ khóa
    proc_signals = 0
    for row in rows[:25]:
        for cell in row:
            if cell is None:
                continue
            s = str(cell).strip()
            if re.match(r'^(bước|step)\s*\d+', s, re.IGNORECASE):
                proc_signals += 2
            if any(c in s for c in ("→", "->", "⟶", "⇒")):
                proc_signals += 1
            if re.search(r'\b(nếu|nếu không|if|else)\b', s, re.IGNORECASE):
                proc_signals += 1
    if proc_signals >= 3:
        return "process"

    # Tín hiệu report: cells merged nhiều
    if _count_merged(ws) > 5:
        return "report"

    # Tín hiệu config: >70% dòng có đúng 2 giá trị (key-value)
    if len(rows) >= 4:
        two_col = sum(
            1 for r in rows
            if sum(1 for v in r if v is not None and str(v).strip()) == 2
        )
        if two_col / len(rows) > 0.70:
            return "config"

    # Tín hiệu data_table: hàng đầu có text, phần còn lại dữ liệu đều
    if len(rows) >= MIN_DATA_ROWS:
        first_row = [v for v in rows[0] if v is not None and str(v).strip()]
        if len(first_row) >= 2:
            text_ratio = sum(1 for v in first_row if isinstance(v, str)) / len(first_row)
            if text_ratio >= 0.5:
                return "data_table"

    # Kiểm tra keyword từ tên sheet sau khi heuristic
    if any(k in name for k in _KW_CATALOG):
        return "data_table"

    return "other"


# =============================================================================
# XỬ LÝ BẢNG DỮ LIỆU (data_table)
# =============================================================================

def _find_header_row(ws: "Worksheet") -> tuple[int, list[str]]:
    """
    Tìm hàng tiêu đề (header row).
    Returns: (1-based row index, [header strings])
    """
    for row_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
        if row_idx > 10:
            break
        values = [v for v in row if v is not None and str(v).strip()]
        if len(values) < 2:
            continue
        # Header thường chứa nhiều text, ít số
        text_ratio = sum(1 for v in values if isinstance(v, str)) / len(values)
        if text_ratio >= 0.5:
            headers = [str(v).strip() if v is not None and str(v).strip() else f"Cột_{i+1}"
                       for i, v in enumerate(row)]
            return row_idx, headers
    return 1, [f"Cột_{i+1}" for i in range(ws.max_column or 1)]


def _row_to_natural_language(headers: list[str], row: tuple, row_num: int) -> str:
    """
    Chuyển 1 dòng dữ liệu → mô tả ngôn ngữ tự nhiên.

    Ví dụ:
      ["Mã SP", "Tên sản phẩm", "Giá bán", "Danh mục"]
      ("SP001", "Coca Cola", 12000, "Nước ngọt")
      →  "Mã SP: SP001; Tên sản phẩm: Coca Cola; Giá bán: 12.000; Danh mục: Nước ngọt."
    """
    row_vals = list(row)
    while len(row_vals) < len(headers):
        row_vals.append(None)

    parts = []
    for h, v in zip(headers, row_vals):
        h = h.strip()
        v_str = _clean_value(v)
        if h and v_str:
            parts.append(f"{h}: {v_str}")

    if not parts:
        return ""
    return "; ".join(parts) + "."


def _process_data_table(
    ws: "Worksheet",
    base_meta: dict,
) -> tuple[list[Document], SheetStats]:
    """Sheet bảng dữ liệu → chunked Documents."""
    stats = SheetStats(sheet_name=base_meta["sheet_name"], document_type="data_table")

    header_row_idx, headers = _find_header_row(ws)

    data_rows: list[tuple] = []
    for row_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
        if row_idx <= header_row_idx:
            continue
        if not any(v is not None and str(v).strip() for v in row):
            continue
        data_rows.append(row)

    if not data_rows:
        stats.warnings.append("Không có dòng dữ liệu sau header")
        return [], stats

    header_str = " | ".join(h for h in headers if h and not h.startswith("Cột_"))
    documents: list[Document] = []

    for chunk_start in range(0, len(data_rows), ROWS_PER_CHUNK):
        chunk = data_rows[chunk_start : chunk_start + ROWS_PER_CHUNK]

        lines = [
            f"[Bảng: {base_meta['sheet_name']} — {base_meta['file_name']}]",
        ]
        if header_str:
            lines.append(f"Các cột: {header_str}")
        lines.append("")

        valid = 0
        for i, row in enumerate(chunk, start=chunk_start + 1):
            nl = _row_to_natural_language(headers, row, i)
            if nl:
                lines.append(f"Dòng {i}: {nl}")
                valid += 1

        if not valid:
            continue

        content = "\n".join(lines)
        if len(content) < MIN_CONTENT_LEN:
            continue

        documents.append(Document(
            page_content=content,
            metadata={
                **base_meta,
                "chunk_type":      "data_rows",
                "chunk_row_start": chunk_start + 1,
                "chunk_row_end":   chunk_start + len(chunk),
                "header_columns":  header_str,
            },
        ))

    stats.rows_processed = len(data_rows)
    stats.chunks_created = len(documents)
    return documents, stats


# =============================================================================
# XỬ LÝ BÁO CÁO (report)
# =============================================================================

def _process_report_sheet(
    ws: "Worksheet",
    base_meta: dict,
) -> tuple[list[Document], SheetStats]:
    """Sheet báo cáo → tóm tắt + danh sách KPI."""
    stats = SheetStats(sheet_name=base_meta["sheet_name"], document_type="report")

    rows = _non_empty_rows(ws)
    if not rows:
        return [], stats

    # Lấy tiêu đề báo cáo (ô đầu có text dài nhất)
    report_title = ""
    for row in rows[:5]:
        for v in row:
            if isinstance(v, str) and len(v.strip()) > 5:
                report_title = v.strip()
                break
        if report_title:
            break

    lines = [f"[Báo cáo: {base_meta['sheet_name']} — {base_meta['file_name']}]"]
    if report_title:
        lines.append(f"Tiêu đề: {report_title}")
    lines.append("")

    kpi_pairs: list[str] = []
    label_buf = ""

    for row in rows:
        row_vals = [v for v in row if v is not None and str(v).strip()]
        if not row_vals:
            continue

        # Cặp label-value (KPI) — 2 ô liền nhau: text + số
        i = 0
        while i < len(row_vals):
            v = row_vals[i]
            v_str = str(v).strip()
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if label_buf:
                    kpi_pairs.append(f"  {label_buf}: {_clean_value(v)}")
                    label_buf = ""
                else:
                    kpi_pairs.append(f"  Giá trị: {_clean_value(v)}")
            elif isinstance(v, str) and v_str:
                # Kiểm tra ô kế tiếp có số không
                if i + 1 < len(row_vals) and isinstance(row_vals[i + 1], (int, float)):
                    kpi_pairs.append(f"  {v_str}: {_clean_value(row_vals[i + 1])}")
                    i += 2
                    continue
                label_buf = v_str
            i += 1

    if kpi_pairs:
        lines.append("Số liệu / KPI:")
        lines.extend(kpi_pairs)
        lines.append("")

    content = "\n".join(lines)
    if len(content) < MIN_CONTENT_LEN:
        return [], stats

    documents = [Document(
        page_content=content,
        metadata={**base_meta, "chunk_type": "report_summary"},
    )]
    stats.rows_processed = len(rows)
    stats.chunks_created = 1
    return documents, stats


# =============================================================================
# XỬ LÝ QUY TRÌNH (process)
# =============================================================================

def _process_process_sheet(
    ws: "Worksheet",
    base_meta: dict,
) -> tuple[list[Document], SheetStats]:
    """Sheet quy trình → mô tả các bước + điều kiện."""
    stats = SheetStats(sheet_name=base_meta["sheet_name"], document_type="process")

    rows = _non_empty_rows(ws)
    if not rows:
        return [], stats

    lines = [f"[Quy trình: {base_meta['sheet_name']} — {base_meta['file_name']}]", ""]

    steps: list[str]      = []
    conditions: list[str] = []
    misc: list[str]       = []

    for row in rows:
        parts = [str(v).strip() for v in row if v is not None and str(v).strip()]
        if not parts:
            continue
        combined = " → ".join(parts) if len(parts) > 1 else parts[0]

        is_condition = bool(re.search(
            r'\b(nếu|nếu không|if\b|else\b|điều kiện|condition|hoặc là|otherwise)\b',
            combined, re.IGNORECASE,
        ))
        is_step = bool(re.match(r'^(bước|step)\s*\d+', combined, re.IGNORECASE))
        has_arrow = any(c in combined for c in ("→", "->", "⟶", "⇒"))

        if is_condition:
            conditions.append(combined)
        elif is_step or has_arrow or len(parts) == 1:
            steps.append(combined)
        else:
            misc.append(combined)

    if steps:
        lines.append("Các bước thực hiện:")
        for i, step in enumerate(steps, 1):
            lines.append(f"  Bước {i}: {step}")
        lines.append("")

    if conditions:
        lines.append("Điều kiện / Nhánh xử lý:")
        for cond in conditions:
            lines.append(f"  - {cond}")
        lines.append("")

    if misc:
        lines.append("Thông tin bổ sung:")
        for m in misc:
            lines.append(f"  {m}")

    content = "\n".join(lines)
    if len(content) < MIN_CONTENT_LEN:
        return [], stats

    documents = [Document(
        page_content=content,
        metadata={**base_meta, "chunk_type": "process_description"},
    )]
    stats.rows_processed = len(steps) + len(conditions) + len(misc)
    stats.chunks_created = 1
    return documents, stats


# =============================================================================
# XỬ LÝ CẤU HÌNH (config)
# =============================================================================

def _process_config_sheet(
    ws: "Worksheet",
    base_meta: dict,
) -> tuple[list[Document], SheetStats]:
    """Sheet cấu hình key-value → Document dễ truy vấn."""
    stats = SheetStats(sheet_name=base_meta["sheet_name"], document_type="config")

    lines = [f"[Cấu hình: {base_meta['sheet_name']} — {base_meta['file_name']}]", ""]
    rows_count = 0

    for row in ws.iter_rows(values_only=True):
        vals = [v for v in row if v is not None and str(v).strip()]
        if not vals:
            continue
        if len(vals) >= 2:
            key = str(vals[0]).strip()
            val = _clean_value(vals[1])
            desc = str(vals[2]).strip() if len(vals) >= 3 else ""
            entry = f"  {key}: {val}"
            if desc:
                entry += f" ({desc})"
            lines.append(entry)
            rows_count += 1
        elif len(vals) == 1:
            # Section header
            lines.append(f"\n{str(vals[0]).strip()}:")

    content = "\n".join(lines)
    if len(content) < MIN_CONTENT_LEN:
        return [], stats

    documents = [Document(
        page_content=content,
        metadata={**base_meta, "chunk_type": "config"},
    )]
    stats.rows_processed = rows_count
    stats.chunks_created = 1
    return documents, stats


# =============================================================================
# XỬ LÝ HƯỚNG DẪN (guide)
# =============================================================================

def _process_instruction_sheet(
    ws: "Worksheet",
    base_meta: dict,
) -> tuple[list[Document], SheetStats]:
    """Sheet hướng dẫn → chunked text có ngữ cảnh đầy đủ."""
    stats = SheetStats(sheet_name=base_meta["sheet_name"], document_type="guide")

    rows = _non_empty_rows(ws)
    if not rows:
        return [], stats

    raw_lines = [f"[Hướng dẫn: {base_meta['sheet_name']} — {base_meta['file_name']}]", ""]
    for row in rows:
        parts = [str(v).strip() for v in row if v is not None and str(v).strip()]
        if parts:
            raw_lines.append("  " + " | ".join(parts))

    raw_text = "\n".join(raw_lines)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks   = splitter.split_text(raw_text)

    documents = [
        Document(
            page_content=chunk,
            metadata={**base_meta, "chunk_type": "guide", "chunk_index": i},
        )
        for i, chunk in enumerate(chunks)
        if len(chunk) >= MIN_CONTENT_LEN
    ]
    stats.rows_processed = len(rows)
    stats.chunks_created = len(documents)
    return documents, stats


# =============================================================================
# XỬ LÝ SHEET KHÔNG XÁC ĐỊNH (other)
# =============================================================================

def _process_generic_sheet(
    ws: "Worksheet",
    base_meta: dict,
) -> tuple[list[Document], SheetStats]:
    """Fallback: thu thập toàn bộ text, chunk theo kích thước."""
    stats = SheetStats(sheet_name=base_meta["sheet_name"], document_type="other")

    lines = [f"[Sheet: {base_meta['sheet_name']} — {base_meta['file_name']}]", ""]
    row_count = 0

    for row in ws.iter_rows(values_only=True):
        parts = [str(v).strip() for v in row if v is not None and str(v).strip()]
        if parts:
            lines.append("  " + " | ".join(parts))
            row_count += 1

    raw_text = "\n".join(lines)
    if len(raw_text) < MIN_CONTENT_LEN:
        return [], stats

    splitter  = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks    = splitter.split_text(raw_text)
    documents = [
        Document(
            page_content=chunk,
            metadata={**base_meta, "chunk_type": "generic", "chunk_index": i},
        )
        for i, chunk in enumerate(chunks)
        if len(chunk) >= MIN_CONTENT_LEN
    ]
    stats.rows_processed = row_count
    stats.chunks_created = len(documents)
    return documents, stats


# =============================================================================
# TRÍCH XUẤT SHAPES / TEXTBOX
# =============================================================================

def _extract_shapes_text(ws: "Worksheet") -> tuple[str, int]:
    """
    Cố gắng trích xuất text từ shapes và textboxes trong worksheet.
    Returns: (combined_text, count_of_shapes_found)

    Nếu không đọc được → trả về ("", 0) và ghi WARNING (không dừng pipeline).
    """
    texts: list[str] = []
    shapes_found = 0

    # ── Method 1: openpyxl drawing API ───────────────────────────────────────
    try:
        drawings = getattr(ws, '_drawings', None) or []
        for drawing in drawings:
            for anchor_attr in ('twoCellAnchors', 'oneCellAnchors', 'absoluteAnchors'):
                for anchor in getattr(drawing, anchor_attr, []):
                    elem = getattr(anchor, '_element', None)
                    if elem is None:
                        continue
                    shapes_found += 1
                    # Tìm tất cả tag <a:t> chứa text
                    for node in elem.iter():
                        tag = node.tag or ""
                        if tag.endswith("}t") or tag == "t":
                            text = (node.text or "").strip()
                            if len(text) > 2:
                                texts.append(text)
    except Exception as exc:
        logger.debug("_extract_shapes_text drawing API: %s", exc)

    # ── Method 2: fallback via _shapes ────────────────────────────────────────
    try:
        for shape in getattr(ws, '_shapes', []):
            shapes_found += 1
            for attr in ('text', 'value', 'title'):
                val = getattr(shape, attr, None)
                if val and str(val).strip():
                    texts.append(str(val).strip())
                    break
    except Exception as exc:
        logger.debug("_extract_shapes_text _shapes fallback: %s", exc)

    combined = "\n".join(texts)
    return combined, shapes_found


# =============================================================================
# HÀM CHÍNH
# =============================================================================

def process_excel(file_path: str | Path) -> WorkbookResult:
    """
    Xử lý workbook Excel → WorkbookResult.

    Với mỗi sheet:
      1. Xác định document_type
      2. Gọi processor tương ứng → list[Document]
      3. Cố gắng extract shapes/textboxes
      4. Ghi log đầy đủ

    Args:
        file_path: Đường dẫn đến .xlsx hoặc .xls

    Returns:
        WorkbookResult với .documents sẵn sàng đưa vào ChromaDB.

    Raises:
        ImportError: nếu openpyxl chưa được cài đặt.
        Exception:   nếu file không đọc được.
    """
    if not _OPENPYXL_AVAILABLE:
        raise ImportError("openpyxl chưa được cài: pip install openpyxl")

    path        = Path(file_path)
    ingest_time = datetime.now().isoformat()
    result      = WorkbookResult(file_name=path.name, file_path=str(path))

    logger.info("=== Bắt đầu xử lý Excel: %s ===", path.name)

    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=False)
    result.total_sheets = len(wb.sheetnames)
    logger.info("  %d sheet(s): %s", result.total_sheets, wb.sheetnames)

    _PROCESSORS = {
        "data_table": _process_data_table,
        "report":     _process_report_sheet,
        "process":    _process_process_sheet,
        "config":     _process_config_sheet,
        "guide":      _process_instruction_sheet,
        "other":      _process_generic_sheet,
    }

    for sheet_name in wb.sheetnames:
        ws       = wb[sheet_name]
        doc_type = detect_sheet_type(ws, sheet_name)
        logger.info("  Sheet %-20s → %s", f"'{sheet_name}'", doc_type)

        base_meta: dict = {
            "source_type":   "excel",
            "source":        str(path),          # dùng cho delete_file_chunks
            "file_name":     path.name,
            "sheet_name":    sheet_name,
            "document_type": doc_type,
            "ingest_time":   ingest_time,
            "version":       "1",
            "collection":    "business_collection",
        }

        # ── Xử lý dữ liệu sheet ───────────────────────────────────────────────
        processor = _PROCESSORS.get(doc_type, _process_generic_sheet)
        try:
            docs, stats = processor(ws, base_meta)
        except Exception as exc:
            logger.error("  [ERROR] Sheet '%s': %s", sheet_name, exc, exc_info=True)
            docs  = []
            stats = SheetStats(sheet_name=sheet_name, document_type=doc_type,
                               warnings=[f"Processing error: {exc}"])

        # ── Trích xuất Shapes / TextBox ───────────────────────────────────────
        shape_text, shapes_count = _extract_shapes_text(ws)
        stats.shapes_found = shapes_count

        if shape_text.strip():
            docs.append(Document(
                page_content=(
                    f"[Shapes/TextBox trong sheet '{sheet_name}' "
                    f"— {path.name}]\n\n{shape_text}"
                ),
                metadata={**base_meta, "chunk_type": "shapes_textboxes"},
            ))
            logger.info("  Shape text: %d ký tự từ %d shapes", len(shape_text), shapes_count)
        elif shapes_count > 0:
            msg = f"Phát hiện {shapes_count} shape nhưng không trích xuất được text"
            logger.warning("  ⚠ Sheet '%s': %s", sheet_name, msg)
            stats.warnings.append(msg)

        result.sheets.append(stats)
        result.documents.extend(docs)

        logger.info(
            "  ✓ %-20s rows=%d  chunks=%d  shapes=%d",
            f"'{sheet_name}'", stats.rows_processed, stats.chunks_created, shapes_count,
        )

    result.total_chunks = len(result.documents)
    result.log_summary()
    return result
