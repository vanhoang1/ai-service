"""
image_processor.py — Flowchart Image Analysis Pipeline

Phân tích ảnh flowchart/diagram bằng llama3.2-vision (Ollama),
trích xuất cấu trúc quy trình, và lưu vào ChromaDB để phục vụ RAG.

Pipeline:
  preprocess_image()          Validate, resize, base64
       ↓
  analyze_flowchart()         Ollama llama3.2-vision → raw structured text
       ↓
  parse_analysis()            Text → FlowchartAnalysis dataclass
       ↓
  build_documents()           3 LangChain Documents (overview | steps | logic)
       ↓
  FlowchartKnowledgeBase      Upsert vào ChromaDB flowchart_collection
       ↓
  query_flowcharts()          Semantic search → context cho RAG

Yêu cầu:
    pip install ollama Pillow langchain-chroma langchain-ollama
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import base64
import hashlib
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

logger = logging.getLogger("image_processor")

# =============================================================================
# OPTIONAL DEPENDENCIES
# =============================================================================

try:
    from PIL import Image as _PilImage, UnidentifiedImageError as _PilError
    _PIL_OK = True
except ImportError:
    _PIL_OK = False
    logger.warning("Pillow chưa cài — bỏ qua tối ưu ảnh. pip install Pillow")

try:
    import ollama as _ollama_sdk
    _OLLAMA_SDK_OK = True
except ImportError:
    _ollama_sdk = None  # type: ignore[assignment]
    _OLLAMA_SDK_OK = False
    logger.warning("ollama SDK chưa cài. pip install ollama")

# =============================================================================
# CONSTANTS & CONFIG
# =============================================================================

FLOWCHART_COLLECTION = "flowchart_collection"
VISION_MODEL         = os.getenv("LLM_VISION_MODEL", "llama3.2-vision")
MAX_IMAGE_DIM        = int(os.getenv("VISION_MAX_DIM", "1920"))
MAX_IMAGE_BYTES      = 10 * 1024 * 1024   # 10 MB
SUPPORTED_EXTS       = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}

# =============================================================================
# DATACLASSES
# =============================================================================

@dataclass
class FlowchartStep:
    index:       int
    name:        str
    description: str = ""


@dataclass
class FlowchartConnection:
    from_step: str
    to_step:   str
    condition: str = ""


@dataclass
class FlowchartAnalysis:
    """Kết quả phân tích có cấu trúc từ llama3.2-vision."""
    overview:                str
    steps:                   list[FlowchartStep]
    connections:             list[FlowchartConnection]
    conditions_and_branches: list[str]
    logic_review:            list[str]
    flow_summary:            str
    raw_text:                str


@dataclass
class ProcessResult:
    """Kết quả toàn bộ pipeline (success hay fail đều trả về object này)."""
    success:            bool
    document_id:        str
    chunks_stored:      int
    analysis:           Optional[FlowchartAnalysis]
    processing_time_ms: int
    error:              Optional[str] = None


# =============================================================================
# 1. TIỀN XỬ LÝ ẢNH
# =============================================================================

def preprocess_image(
    image_path: str | Path,
    max_dim:    int = MAX_IMAGE_DIM,
) -> tuple[bytes, str]:
    """
    Xác thực, tối ưu kích thước, và chuyển đổi ảnh sang Base64.

    Các bước:
      1. Kiểm tra file tồn tại và đúng định dạng
      2. Kiểm tra kích thước không vượt 10 MB
      3. Convert sang RGB nếu cần (RGBA, palette → RGB)
      4. Resize nếu chiều lớn hơn max_dim (giữ tỷ lệ)
      5. Lưu lại dạng PNG lossless
      6. Encode base64 UTF-8

    Args:
        image_path: Đường dẫn file ảnh.
        max_dim:    Chiều dài tối đa cho phép (pixel), mặc định 1920.

    Returns:
        (optimized_bytes, base64_string)

    Raises:
        FileNotFoundError: File không tồn tại.
        ValueError:        Định dạng không hỗ trợ hoặc file quá lớn.
    """
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"File ảnh không tồn tại: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(
            f"Định dạng không hỗ trợ: '{ext}'. "
            f"Hỗ trợ: {', '.join(sorted(SUPPORTED_EXTS))}"
        )

    raw_bytes = path.read_bytes()
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"File quá lớn: {len(raw_bytes) // 1024 // 1024} MB "
            f"(tối đa {MAX_IMAGE_BYTES // 1024 // 1024} MB)"
        )

    optimized = raw_bytes

    if _PIL_OK:
        try:
            with _PilImage.open(BytesIO(raw_bytes)) as img:
                orig_w, orig_h = img.size

                # Đảm bảo mode RGB (cần cho PNG/model input)
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")

                # Resize nếu vượt max_dim (giữ aspect ratio)
                if max(orig_w, orig_h) > max_dim:
                    scale    = max_dim / max(orig_w, orig_h)
                    new_size = (int(orig_w * scale), int(orig_h * scale))
                    img      = img.resize(new_size, _PilImage.LANCZOS)
                    logger.info(
                        "preprocess_image [%s]: resize %dx%d → %dx%d",
                        path.name, orig_w, orig_h, *new_size,
                    )

                buf = BytesIO()
                img.save(buf, format="PNG", optimize=True)
                optimized = buf.getvalue()

            logger.debug(
                "preprocess_image [%s]: %d B → %d B (PNG)",
                path.name, len(raw_bytes), len(optimized),
            )
        except (_PilError, Exception) as exc:
            logger.warning(
                "PIL preprocessing thất bại cho '%s' — dùng raw bytes: %s",
                path.name, exc,
            )
            optimized = raw_bytes
    else:
        logger.debug("Pillow không có — bỏ qua tối ưu kích thước")

    b64 = base64.b64encode(optimized).decode("utf-8")
    return optimized, b64


def image_bytes_to_b64(image_bytes: bytes) -> str:
    """Encode bytes ảnh (đã tải từ Excel hoặc bộ nhớ) sang base64 string."""
    if _PIL_OK:
        try:
            with _PilImage.open(BytesIO(image_bytes)) as img:
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                w, h = img.size
                if max(w, h) > MAX_IMAGE_DIM:
                    scale    = MAX_IMAGE_DIM / max(w, h)
                    img      = img.resize((int(w * scale), int(h * scale)), _PilImage.LANCZOS)
                buf = BytesIO()
                img.save(buf, format="PNG", optimize=True)
                return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception:
            pass
    return base64.b64encode(image_bytes).decode("utf-8")


# =============================================================================
# 2. PROMPT BUILDER
# =============================================================================

_SYSTEM_PROMPT = """
You are an expert business process analyst specializing in flowchart and process diagram analysis.
Your ONLY task is to analyze the image provided and produce a structured analysis.

STRICT OUTPUT RULES — VIOLATION = INVALID RESPONSE:
1. Your response MUST start with ---BEGIN ANALYSIS--- on its own line.
2. Your response MUST end with ---END ANALYSIS--- on its own line.
3. Include ALL six sections: OVERVIEW, STEPS, CONNECTIONS, CONDITIONS_AND_BRANCHES, LOGIC_REVIEW, FLOW_SUMMARY.
4. Do NOT write anything before ---BEGIN ANALYSIS--- or after ---END ANALYSIS---.
5. Analyze ONLY what is VISUALLY PRESENT in the image. Do not invent elements.
6. If a section has no content, write exactly: N/A
7. FLOW_SUMMARY must be a SINGLE sentence, maximum 200 characters.
""".strip()

_USER_TEMPLATE = """\
Analyze the flowchart/diagram in the attached image.

{context_block}
Provide the analysis in EXACTLY this format:

---BEGIN ANALYSIS---

## OVERVIEW
[2-4 sentences describing the overall purpose, scope, and context of this flowchart]

## STEPS
[List every node, box, or action step visible, numbered sequentially]
1. [Node/Step Name]: [What this step does or represents]
2. [Node/Step Name]: [What this step does or represents]

## CONNECTIONS
[List every arrow or connection line between elements]
- [FROM element] → [TO element]: [Condition, label, or "unconditional"]

## CONDITIONS_AND_BRANCHES
[List every decision diamond, gate, or branch point and its outcomes]
- [Decision question or label]: [Option YES/True path | Option NO/False path]

## LOGIC_REVIEW
[Evaluate correctness, completeness, and identify issues]
- ✓ [An aspect that is logically correct or well-defined]
- ⚠ [A potential issue, ambiguity, missing step, dead end, or logical error]

## FLOW_SUMMARY
[Single sentence — the complete essence of this process in ≤200 characters]

---END ANALYSIS---"""


def _build_user_prompt(context: dict | None = None) -> str:
    ctx_lines = []
    if context:
        if context.get("source_file"):
            ctx_lines.append(f"Source Excel file: {context['source_file']}")
        if context.get("sheet_name"):
            ctx_lines.append(f"Sheet name: {context['sheet_name']}")
    context_block = ("Context:\n" + "\n".join(f"  {l}" for l in ctx_lines) + "\n\n") if ctx_lines else ""
    return _USER_TEMPLATE.format(context_block=context_block)


# =============================================================================
# 3. VISION ANALYSIS — OLLAMA llama3.2-vision
# =============================================================================

def analyze_flowchart(
    image_b64:   str,
    context:     dict | None = None,
    ollama_host: str | None  = None,
    timeout_s:   int         = 120,
) -> str:
    """
    Gửi ảnh flowchart đến Ollama llama3.2-vision, nhận phân tích có cấu trúc.

    Args:
        image_b64:   Base64-encoded PNG/JPG.
        context:     {'source_file': ..., 'sheet_name': ...} để bổ sung prompt.
        ollama_host: URL Ollama (mặc định từ env OLLAMA_API_BASE).
        timeout_s:   Timeout giây.

    Returns:
        Raw analysis text (có delimiters ---BEGIN/END ANALYSIS---).

    Raises:
        ImportError:     ollama SDK chưa cài.
        ConnectionError: Không kết nối được Ollama.
        RuntimeError:    Model lỗi hoặc response rỗng.
    """
    if not _OLLAMA_SDK_OK:
        raise ImportError("ollama SDK chưa cài: pip install ollama")

    host = (
        ollama_host
        or os.getenv("OLLAMA_API_BASE")
        or os.getenv("OLLAMA_BASE_URL")
        or "http://localhost:11434"
    )

    client = _ollama_sdk.Client(host=host)

    messages = [
        {"role": "system",  "content": _SYSTEM_PROMPT},
        {
            "role":    "user",
            "content": _build_user_prompt(context),
            "images":  [image_b64],
        },
    ]

    logger.info(
        "analyze_flowchart: %s @ %s  (image_b64 len=%d)",
        VISION_MODEL, host, len(image_b64),
    )
    t0 = time.perf_counter()

    try:
        response = client.chat(
            model=VISION_MODEL,
            messages=messages,
            options={
                "temperature": 0.05,   # Gần deterministic để ổn định cấu trúc
                "num_predict": 3000,
            },
        )
    except Exception as exc:
        err = str(exc)
        if any(k in err.lower() for k in ("connection", "refused", "timeout", "connect")):
            raise ConnectionError(
                f"Không kết nối được Ollama tại {host}: {exc}"
            ) from exc
        raise RuntimeError(f"Ollama API error: {exc}") from exc

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    # Hỗ trợ cả dict-style và object-style response
    raw: str = ""
    try:
        raw = response["message"]["content"]
    except (KeyError, TypeError):
        try:
            raw = response.message.content  # type: ignore[union-attr]
        except Exception:
            pass

    if not raw.strip():
        raise RuntimeError(
            f"Model '{VISION_MODEL}' trả về response rỗng sau {elapsed_ms}ms. "
            "Kiểm tra model đã pull chưa: ollama pull llama3.2-vision"
        )

    logger.info(
        "analyze_flowchart: %d ký tự nhận sau %dms",
        len(raw), elapsed_ms,
    )
    return raw


# =============================================================================
# 4. RESPONSE PARSER
# =============================================================================

_SECTIONS = ["OVERVIEW", "STEPS", "CONNECTIONS",
             "CONDITIONS_AND_BRANCHES", "LOGIC_REVIEW", "FLOW_SUMMARY"]


def _extract_section(body: str, header: str) -> str:
    """Trích xuất nội dung một section ## HEADER ... đến section kế tiếp."""
    idx = _SECTIONS.index(header)
    next_headers = _SECTIONS[idx + 1 :]

    pattern = (
        r"##\s+" + re.escape(header) + r"\s*\n"
        r"(.*?)"
        r"(?=##\s+(?:" + "|".join(re.escape(h) for h in next_headers) + r")"
        r"|---END ANALYSIS---|$)"
    ) if next_headers else (
        r"##\s+" + re.escape(header) + r"\s*\n(.*?)(?=---END ANALYSIS---|$)"
    )

    m = re.search(pattern, body, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _parse_steps(txt: str) -> list[FlowchartStep]:
    steps: list[FlowchartStep] = []
    # Ưu tiên "N. Name: Description"
    for m in re.finditer(r"^\s*(\d+)\.\s*([^:\n]+?):\s*(.+)$", txt, re.MULTILINE):
        steps.append(FlowchartStep(
            index=int(m.group(1)),
            name=m.group(2).strip(),
            description=m.group(3).strip(),
        ))
    if not steps:
        # Fallback: "N. Anything"
        for m in re.finditer(r"^\s*(\d+)\.\s*(.+)$", txt, re.MULTILINE):
            steps.append(FlowchartStep(
                index=int(m.group(1)),
                name=m.group(2).strip(),
            ))
    return steps


def _parse_connections(txt: str) -> list[FlowchartConnection]:
    conns: list[FlowchartConnection] = []
    for line in txt.splitlines():
        line = line.strip().lstrip("-•* ").strip()
        # FROM → TO: condition
        m = re.match(r"(.+?)\s*(?:→|->|⟶|⇒)\s*(.+?)(?::\s*(.+))?$", line)
        if m:
            frm, to, cond = m.group(1).strip(), m.group(2).strip(), (m.group(3) or "").strip()
            if frm and to:
                conns.append(FlowchartConnection(from_step=frm, to_step=to, condition=cond))
    return conns


def _parse_bullets(txt: str) -> list[str]:
    items = []
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.lower() in ("n/a", "none", "không có", "không"):
            continue
        cleaned = re.sub(r"^[-•*✓⚠✗]\s*", "", line).strip()
        if cleaned:
            items.append(cleaned)
    return items


def parse_analysis(raw_text: str) -> FlowchartAnalysis:
    """
    Phân tích cú pháp văn bản thô từ llama3.2-vision → FlowchartAnalysis.

    Xử lý graceful nếu model thiếu section hoặc sai format —
    trả về FlowchartAnalysis với các field mặc định thay vì raise.
    """
    # Cô lập nội dung giữa delimiters
    begin = re.search(r"---BEGIN ANALYSIS---", raw_text, re.IGNORECASE)
    end   = re.search(r"---END ANALYSIS---",   raw_text, re.IGNORECASE)

    body = raw_text
    if begin:
        body = raw_text[begin.end():]
    if end:
        end_pos = raw_text.rfind("---END ANALYSIS---")
        body = raw_text[(begin.end() if begin else 0) : end_pos]

    overview  = _extract_section(body, "OVERVIEW")
    steps_txt = _extract_section(body, "STEPS")
    conn_txt  = _extract_section(body, "CONNECTIONS")
    cond_txt  = _extract_section(body, "CONDITIONS_AND_BRANCHES")
    logic_txt = _extract_section(body, "LOGIC_REVIEW")
    summary   = _extract_section(body, "FLOW_SUMMARY")

    # FLOW_SUMMARY fallback: lấy dòng đơn gần nhất
    if not summary:
        m = re.search(r"##\s*FLOW_SUMMARY\s*\n(.+)", raw_text, re.IGNORECASE)
        if m:
            summary = m.group(1).strip()
    # Giữ summary ≤ 200 ký tự
    if summary and len(summary) > 200:
        summary = summary[:197] + "..."

    return FlowchartAnalysis(
        overview                = overview  or "Không trích xuất được tổng quan.",
        steps                   = _parse_steps(steps_txt),
        connections             = _parse_connections(conn_txt),
        conditions_and_branches = _parse_bullets(cond_txt),
        logic_review            = _parse_bullets(logic_txt),
        flow_summary            = summary   or "Không có tóm tắt.",
        raw_text                = raw_text,
    )


# =============================================================================
# 5. DOCUMENT BUILDER
# =============================================================================

def _doc_id(source_file: str, sheet_name: str, chunk_type: str) -> str:
    """Tạo ID xác định (deterministic) cho ChromaDB document."""
    src   = hashlib.md5(source_file.encode()).hexdigest()[:8]
    sheet = hashlib.md5(sheet_name.encode()).hexdigest()[:8]
    return f"fc_{src}_{sheet}_{chunk_type}"


def _source_key(source_file: str, sheet_name: str) -> str:
    """Composite key dùng để filter khi upsert (delete old + add new)."""
    return f"{source_file}::{sheet_name}"


def build_documents(
    analysis:    FlowchartAnalysis,
    metadata:    dict,
) -> list[Document]:
    """
    Tạo 3 LangChain Documents từ FlowchartAnalysis để lưu vào ChromaDB.

    Mỗi chunk giải quyết một loại câu hỏi RAG khác nhau:
      overview — "Quy trình này làm gì?"
      steps    — "Bước nào đến sau bước X?"
      logic    — "Có lỗi logic không? Điều kiện nào dẫn đến Y?"

    Args:
        analysis: Kết quả phân tích từ parse_analysis().
        metadata: Dict chứa source_file, sheet_name, processed_at, ...

    Returns:
        List 3 Document với metadata đầy đủ.
    """
    source_file  = str(metadata.get("source_file", "unknown"))
    sheet_name   = str(metadata.get("sheet_name",  "unknown"))
    processed_at = metadata.get("processed_at", datetime.now().isoformat())
    sk           = _source_key(source_file, sheet_name)

    base_meta: dict = {
        # Metadata bắt buộc theo spec
        "source_type":  "flowchart_image",
        "source":        source_file,
        "source_file":   source_file,
        "sheet_name":    sheet_name,
        "processed_at":  processed_at,
        "flow_summary":  analysis.flow_summary,
        # Internal
        "source_key":   sk,
        "collection":   FLOWCHART_COLLECTION,
        # Extra fields từ caller
        **{k: str(v) for k, v in metadata.items()
           if k not in ("source_file", "sheet_name", "processed_at")},
    }

    docs: list[Document] = []

    # ── Doc 1: OVERVIEW ───────────────────────────────────────────────────────
    ov_lines = [
        f"[Flowchart Overview — {source_file} / Sheet: {sheet_name}]",
        "",
        f"Tóm tắt: {analysis.flow_summary}",
        "",
        "Mô tả tổng quan:",
        analysis.overview,
    ]
    docs.append(Document(
        page_content="\n".join(ov_lines),
        metadata={
            **base_meta,
            "chunk_type": "overview",
            "doc_id":     _doc_id(source_file, sheet_name, "overview"),
        },
    ))

    # ── Doc 2: STEPS ──────────────────────────────────────────────────────────
    st_lines = [
        f"[Flowchart Steps — {source_file} / Sheet: {sheet_name}]",
        "",
        "Các bước trong quy trình:",
    ]
    if analysis.steps:
        for s in analysis.steps:
            desc = f": {s.description}" if s.description else ""
            st_lines.append(f"  {s.index}. {s.name}{desc}")
    else:
        st_lines.append("  (Không nhận dạng được bước nào)")

    if analysis.connections:
        st_lines += ["", "Kết nối / Mũi tên:"]
        for c in analysis.connections:
            label = f"  [{c.condition}]" if c.condition and c.condition.lower() != "unconditional" else ""
            st_lines.append(f"  {c.from_step} → {c.to_step}{label}")

    docs.append(Document(
        page_content="\n".join(st_lines),
        metadata={
            **base_meta,
            "chunk_type":       "steps",
            "doc_id":           _doc_id(source_file, sheet_name, "steps"),
            "step_count":       str(len(analysis.steps)),
            "connection_count": str(len(analysis.connections)),
        },
    ))

    # ── Doc 3: LOGIC ──────────────────────────────────────────────────────────
    lg_lines = [
        f"[Flowchart Logic — {source_file} / Sheet: {sheet_name}]",
        "",
    ]
    if analysis.conditions_and_branches:
        lg_lines += ["Điều kiện và nhánh xử lý:"]
        for c in analysis.conditions_and_branches:
            lg_lines.append(f"  - {c}")
        lg_lines.append("")

    lg_lines.append("Đánh giá tính hợp lệ:")
    if analysis.logic_review:
        for r in analysis.logic_review:
            prefix = "⚠" if "⚠" in r or "issue" in r.lower() or "lỗi" in r.lower() else "✓"
            lg_lines.append(f"  {prefix} {r.lstrip('✓⚠ ')}")
    else:
        lg_lines.append("  ✓ Không phát hiện vấn đề logic rõ ràng.")

    has_issues = any(
        "⚠" in r or "issue" in r.lower() or "missing" in r.lower()
        for r in analysis.logic_review
    )

    docs.append(Document(
        page_content="\n".join(lg_lines),
        metadata={
            **base_meta,
            "chunk_type":  "logic",
            "doc_id":      _doc_id(source_file, sheet_name, "logic"),
            "has_issues":  str(has_issues),   # ChromaDB metadata must be primitive str/int/float/bool
        },
    ))

    return docs


# =============================================================================
# 6. FLOWCHART KNOWLEDGE BASE — ChromaDB flowchart_collection
# =============================================================================

class FlowchartKnowledgeBase:
    """
    Interface ChromaDB chuyên dụng cho flowchart_collection.

    - Dùng cùng thư mục chroma_db/ và embedding model với LocalKnowledgeBase
      (được import từ vector_store.py).
    - Singleton: toàn bộ pipeline chia sẻ 1 instance.
    - Upsert = delete_by_source_key + add_documents (không trùng lặp).
    """

    _instance: "FlowchartKnowledgeBase | None" = None
    _init_lock = threading.Lock()

    def __new__(cls) -> "FlowchartKnowledgeBase":
        with cls._init_lock:
            if cls._instance is None:
                obj = super().__new__(cls)
                obj._store   = None   # type: ignore[attr-defined]
                obj._ready   = False  # type: ignore[attr-defined]
                cls._instance = obj
        return cls._instance  # type: ignore[return-value]

    # ── Lazy init ─────────────────────────────────────────────────────────────

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        with self._init_lock:
            if self._ready:
                return
            try:
                from vector_store import CHROMA_BASE_PATH, EMBEDDING_MODEL, OLLAMA_BASE_URL
                from langchain_chroma import Chroma
                from langchain_ollama import OllamaEmbeddings

                base_url = (
                    os.getenv("OLLAMA_API_BASE")
                    or os.getenv("OLLAMA_BASE_URL")
                    or OLLAMA_BASE_URL
                )
                emb_model = os.getenv("LLM_EMBEDDING_MODEL") or EMBEDDING_MODEL

                db_path = CHROMA_BASE_PATH / FLOWCHART_COLLECTION
                db_path.mkdir(parents=True, exist_ok=True)

                embeddings = OllamaEmbeddings(base_url=base_url, model=emb_model)
                self._store = Chroma(
                    collection_name=FLOWCHART_COLLECTION,
                    embedding_function=embeddings,
                    persist_directory=str(db_path),
                )
                self._ready = True
                logger.info(
                    "FlowchartKnowledgeBase ready — collection=%s  path=%s  embed=%s",
                    FLOWCHART_COLLECTION, db_path, emb_model,
                )
            except Exception as exc:
                raise RuntimeError(f"FlowchartKnowledgeBase init thất bại: {exc}") from exc

    # ── Core operations ───────────────────────────────────────────────────────

    def upsert(
        self,
        documents:  list[Document],
        source_key: str,
    ) -> int:
        """
        Upsert: xóa tất cả documents có source_key trùng, sau đó thêm mới.

        Đây là cách an toàn nhất để tránh duplicate trong ChromaDB vì
        LangChain Chroma.add_documents không hỗ trợ true upsert.

        Args:
            documents:  Documents từ build_documents().
            source_key: "{source_file}::{sheet_name}" để nhận dạng tập docs cũ.

        Returns:
            Số documents đã lưu thành công.
        """
        self._ensure_ready()

        # Bước 1: xóa docs cũ
        old_deleted = self._delete_by_source_key(source_key)
        if old_deleted:
            logger.info(
                "FlowchartKB upsert: xóa %d docs cũ (source_key=%s)",
                old_deleted, source_key,
            )

        # Bước 2: thêm mới
        if not documents:
            return 0
        try:
            self._store.add_documents(documents)
            logger.info(
                "FlowchartKB upsert: +%d docs (source_key=%s)",
                len(documents), source_key,
            )
            return len(documents)
        except Exception as exc:
            logger.error("FlowchartKB.upsert add_documents thất bại: %s", exc)
            raise

    def _delete_by_source_key(self, source_key: str) -> int:
        """Xóa tất cả documents có metadata.source_key == source_key."""
        try:
            raw_coll = self._store._collection
            result   = raw_coll.get(
                where={"source_key": {"$eq": source_key}},
                include=[],
            )
            ids = result.get("ids", [])
            if ids:
                raw_coll.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            logger.warning("_delete_by_source_key(%s): %s", source_key, exc)
            return 0

    def query(
        self,
        query_text:  str,
        top_k:       int = 5,
        source_file: str | None = None,
        chunk_type:  str | None = None,
    ) -> list[dict]:
        """
        Tìm kiếm tương đồng (vector similarity) trong flowchart_collection.

        Args:
            query_text:  Câu hỏi về quy trình.
            top_k:       Số kết quả tối đa.
            source_file: Lọc theo tên file Excel gốc (optional).
            chunk_type:  Lọc theo loại chunk: 'overview' | 'steps' | 'logic' (optional).

        Returns:
            List dicts: rank, score, content, metadata, source_file,
                        sheet_name, flow_summary, chunk_type.
        """
        self._ensure_ready()

        # Xây filter ChromaDB
        where: dict | None = None
        filters = []
        if source_file:
            filters.append({"source_file": {"$eq": source_file}})
        if chunk_type:
            filters.append({"chunk_type": {"$eq": chunk_type}})

        if len(filters) == 1:
            where = filters[0]
        elif len(filters) > 1:
            where = {"$and": filters}

        try:
            raw = self._store.similarity_search_with_score(
                query=query_text,
                k=top_k,
                filter=where,
            )
        except Exception as exc:
            logger.error("FlowchartKB.query lỗi: %s", exc)
            return []

        results = []
        for rank, (doc, distance) in enumerate(raw, start=1):
            similarity = round(1.0 / (1.0 + float(distance)), 4)
            meta       = doc.metadata
            results.append({
                "rank":         rank,
                "score":        similarity,
                "content":      doc.page_content,
                "metadata":     meta,
                # Trường hỗ trợ query nhanh
                "source_file":  meta.get("source_file", ""),
                "sheet_name":   meta.get("sheet_name",  ""),
                "flow_summary": meta.get("flow_summary", ""),
                "chunk_type":   meta.get("chunk_type",  ""),
                "has_issues":   meta.get("has_issues",  ""),
                "processed_at": meta.get("processed_at",""),
            })

        return results

    def get_stats(self) -> dict:
        """Thống kê collection: số documents, danh sách source files."""
        self._ensure_ready()
        try:
            raw_coll = self._store._collection
            count    = raw_coll.count()
            # Lấy danh sách source files duy nhất
            all_meta = raw_coll.get(include=["metadatas"])
            sources  = sorted({
                m.get("source_file", "unknown")
                for m in (all_meta.get("metadatas") or [])
                if m
            })
            return {
                "collection":     FLOWCHART_COLLECTION,
                "document_count": count,
                "source_files":   sources,
            }
        except Exception as exc:
            logger.warning("FlowchartKB.get_stats: %s", exc)
            return {"collection": FLOWCHART_COLLECTION, "document_count": -1, "error": str(exc)}

    def delete_by_source_file(self, source_file: str) -> int:
        """Xóa TẤT CẢ documents của một file Excel cụ thể."""
        self._ensure_ready()
        try:
            raw_coll = self._store._collection
            result   = raw_coll.get(
                where={"source_file": {"$eq": source_file}},
                include=[],
            )
            ids = result.get("ids", [])
            if ids:
                raw_coll.delete(ids=ids)
                logger.info("Đã xóa %d docs của source_file='%s'", len(ids), source_file)
            return len(ids)
        except Exception as exc:
            logger.error("delete_by_source_file(%s): %s", source_file, exc)
            return 0


def get_flowchart_kb() -> FlowchartKnowledgeBase:
    """Trả về singleton FlowchartKnowledgeBase."""
    return FlowchartKnowledgeBase()


# =============================================================================
# 7. MAIN PIPELINE
# =============================================================================

def process_flowchart_image(
    image_path:     str | Path,
    source_file:    str       = "",
    sheet_name:     str       = "",
    extra_metadata: dict | None = None,
    ollama_host:    str | None  = None,
) -> ProcessResult:
    """
    Pipeline đầy đủ: preprocess → analyze → parse → store.

    Luôn trả về ProcessResult — kiểm tra .success và .error.

    Args:
        image_path:     Đường dẫn file ảnh.
        source_file:    Tên file Excel gốc (ví dụ: "process_flow.xlsx").
        sheet_name:     Tên sheet chứa flowchart.
        extra_metadata: Metadata bổ sung tùy chọn.
        ollama_host:    Override URL Ollama.

    Returns:
        ProcessResult với analysis, chunks_stored, timing.
    """
    t0          = time.monotonic()
    path        = Path(image_path)
    source_file = source_file or path.stem
    sheet_name  = sheet_name  or "Sheet1"
    base_id     = _doc_id(source_file, sheet_name, "base")

    def _fail(msg: str, analysis: FlowchartAnalysis | None = None) -> ProcessResult:
        return ProcessResult(
            success=False,
            document_id=base_id,
            chunks_stored=0,
            analysis=analysis,
            processing_time_ms=int((time.monotonic() - t0) * 1000),
            error=msg,
        )

    # ── Step 1: Preprocess ────────────────────────────────────────────────────
    logger.info("=== process_flowchart_image: %s ===", path.name)
    try:
        _, image_b64 = preprocess_image(path)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Preprocess thất bại: %s", exc)
        return _fail(str(exc))

    # ── Step 2: Vision Analysis ───────────────────────────────────────────────
    context = {"source_file": source_file, "sheet_name": sheet_name}
    try:
        raw_text = analyze_flowchart(image_b64, context, ollama_host=ollama_host)
    except ImportError as exc:
        return _fail(str(exc))
    except ConnectionError as exc:
        logger.error("Ollama connection: %s", exc)
        return _fail(str(exc))
    except RuntimeError as exc:
        logger.error("Vision analysis: %s", exc)
        return _fail(str(exc))

    # ── Step 3: Parse ─────────────────────────────────────────────────────────
    analysis = parse_analysis(raw_text)
    logger.info(
        "Parsed: %d steps, %d connections, %d logic items",
        len(analysis.steps), len(analysis.connections), len(analysis.logic_review),
    )

    # ── Step 4: Build Documents ───────────────────────────────────────────────
    metadata = {
        "source_file":  source_file,
        "sheet_name":   sheet_name,
        "processed_at": datetime.now().isoformat(),
        "image_path":   str(path),
        **(extra_metadata or {}),
    }
    documents = build_documents(analysis, metadata)

    # ── Step 5: Upsert ChromaDB ───────────────────────────────────────────────
    sk = _source_key(source_file, sheet_name)
    try:
        kb     = get_flowchart_kb()
        stored = kb.upsert(documents, source_key=sk)
    except Exception as exc:
        logger.error("ChromaDB upsert thất bại: %s", exc, exc_info=True)
        return _fail(f"ChromaDB error: {exc}", analysis=analysis)

    elapsed = int((time.monotonic() - t0) * 1000)
    logger.info(
        "=== DONE: source=%s  sheet=%s  chunks=%d  time=%dms ===",
        source_file, sheet_name, stored, elapsed,
    )

    return ProcessResult(
        success=True,
        document_id=base_id,
        chunks_stored=stored,
        analysis=analysis,
        processing_time_ms=elapsed,
    )


def process_image_bytes(
    image_bytes:    bytes,
    source_file:    str,
    sheet_name:     str       = "Sheet1",
    image_name:     str       = "flowchart.png",
    extra_metadata: dict | None = None,
    ollama_host:    str | None  = None,
) -> ProcessResult:
    """
    Xử lý ảnh từ bytes (khi ảnh được trích xuất từ Excel trong memory).
    Dùng khi không muốn ghi file temp ra disk.
    """
    t0     = time.monotonic()
    base_id = _doc_id(source_file, sheet_name, "base")

    def _fail(msg: str) -> ProcessResult:
        return ProcessResult(
            success=False,
            document_id=base_id,
            chunks_stored=0,
            analysis=None,
            processing_time_ms=int((time.monotonic() - t0) * 1000),
            error=msg,
        )

    if not image_bytes:
        return _fail("image_bytes rỗng")

    if len(image_bytes) > MAX_IMAGE_BYTES:
        return _fail(f"Image quá lớn: {len(image_bytes) // 1024 // 1024} MB")

    try:
        image_b64 = image_bytes_to_b64(image_bytes)
    except Exception as exc:
        return _fail(f"Encode base64 thất bại: {exc}")

    context = {"source_file": source_file, "sheet_name": sheet_name}
    try:
        raw_text = analyze_flowchart(image_b64, context, ollama_host=ollama_host)
    except (ImportError, ConnectionError, RuntimeError) as exc:
        return _fail(str(exc))

    analysis  = parse_analysis(raw_text)
    metadata  = {
        "source_file":  source_file,
        "sheet_name":   sheet_name,
        "image_name":   image_name,
        "processed_at": datetime.now().isoformat(),
        **(extra_metadata or {}),
    }
    documents = build_documents(analysis, metadata)
    sk        = _source_key(source_file, sheet_name)

    try:
        stored = get_flowchart_kb().upsert(documents, source_key=sk)
    except Exception as exc:
        return _fail(f"ChromaDB upsert: {exc}")

    return ProcessResult(
        success=True,
        document_id=base_id,
        chunks_stored=stored,
        analysis=analysis,
        processing_time_ms=int((time.monotonic() - t0) * 1000),
    )


# =============================================================================
# 8. QUERY FUNCTION
# =============================================================================

def query_flowcharts(
    query:       str,
    top_k:       int = 5,
    source_file: str | None = None,
    chunk_type:  str | None = None,
) -> list[dict]:
    """
    Tìm kiếm tương đồng trong flowchart_collection.

    Ví dụ:
      results = query_flowcharts(
          "Quy trình phê duyệt trong file process.xlsx có bước nào lỗi không?",
          source_file="process.xlsx",
      )
      for r in results:
          print(r["score"], r["flow_summary"])
          print(r["content"])

    Args:
        query:       Câu hỏi bằng ngôn ngữ tự nhiên.
        top_k:       Số kết quả trả về (mặc định 5).
        source_file: Lọc theo tên file Excel gốc (optional).
        chunk_type:  Lọc theo loại: 'overview' | 'steps' | 'logic' (optional).

    Returns:
        List[dict] mỗi phần tử gồm:
          rank, score, content, metadata, source_file, sheet_name,
          flow_summary, chunk_type, has_issues, processed_at.
        Trả về [] nếu không tìm được hoặc lỗi.
    """
    if not query.strip():
        logger.warning("query_flowcharts: query rỗng")
        return []

    try:
        kb = get_flowchart_kb()
        return kb.query(query, top_k=top_k, source_file=source_file, chunk_type=chunk_type)
    except Exception as exc:
        logger.error("query_flowcharts lỗi: %s", exc)
        return []


# =============================================================================
# 9. EXCEL IMAGE EXTRACTOR (BONUS)
# =============================================================================

def extract_images_from_excel(
    excel_path: str | Path,
) -> list[dict]:
    """
    Trích xuất tất cả ảnh nhúng từ file Excel.

    Sử dụng openpyxl + zipfile để lấy bytes ảnh và ánh xạ sheet.

    Returns:
        List[dict] mỗi phần tử gồm:
          sheet_name, image_name, image_bytes, ext

    Raises:
        ImportError: openpyxl chưa cài.
        FileNotFoundError: File không tồn tại.
    """
    try:
        import openpyxl
        import zipfile as _zipfile
    except ImportError as exc:
        raise ImportError("openpyxl chưa cài: pip install openpyxl") from exc

    path = Path(excel_path)
    if not path.is_file():
        raise FileNotFoundError(f"File không tồn tại: {path}")

    # ── Đọc tất cả file media từ ZIP ─────────────────────────────────────────
    media_map: dict[str, bytes] = {}
    with _zipfile.ZipFile(str(path), "r") as z:
        for entry in z.namelist():
            if entry.startswith("xl/media/"):
                ext = Path(entry).suffix.lower()
                if ext in SUPPORTED_EXTS:
                    media_map[Path(entry).name] = z.read(entry)

    if not media_map:
        logger.info("extract_images_from_excel: không có ảnh trong %s", path.name)
        return []

    # ── Ánh xạ ảnh → sheet qua openpyxl _images ──────────────────────────────
    results: list[dict] = []
    sheet_mapped: set[str] = set()

    try:
        wb = openpyxl.load_workbook(str(path), data_only=True)
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            for img_obj in getattr(ws, "_images", []):
                try:
                    img_ref  = str(getattr(img_obj, "ref", "") or "")
                    img_name = Path(img_ref).name if img_ref else ""
                    if img_name and img_name in media_map:
                        ext = Path(img_name).suffix.lower()
                        results.append({
                            "sheet_name":  sheet_name,
                            "image_name":  img_name,
                            "image_bytes": media_map[img_name],
                            "ext":         ext,
                        })
                        sheet_mapped.add(img_name)
                except Exception:
                    pass
    except Exception as exc:
        logger.warning("Không đọc được _images từ sheets (%s): %s", path.name, exc)

    # Các ảnh chưa được map vào sheet nào → gán sheet "unknown"
    for img_name, img_bytes in media_map.items():
        if img_name not in sheet_mapped:
            ext = Path(img_name).suffix.lower()
            results.append({
                "sheet_name":  "unknown",
                "image_name":  img_name,
                "image_bytes": img_bytes,
                "ext":         ext,
            })

    logger.info(
        "extract_images_from_excel [%s]: %d ảnh tìm thấy",
        path.name, len(results),
    )
    return results


def process_all_flowcharts_from_excel(
    excel_path:  str | Path,
    ollama_host: str | None = None,
) -> list[ProcessResult]:
    """
    Trích xuất tất cả ảnh từ Excel rồi phân tích từng ảnh.

    Tiện ích tích hợp: extract_images_from_excel() + process_image_bytes().

    Returns:
        List[ProcessResult], một item per image.
    """
    path    = Path(excel_path)
    images  = extract_images_from_excel(path)
    results = []

    for item in images:
        logger.info(
            "process_all_flowcharts: xử lý %s (sheet=%s)",
            item["image_name"], item["sheet_name"],
        )
        result = process_image_bytes(
            image_bytes=item["image_bytes"],
            source_file=path.name,
            sheet_name=item["sheet_name"],
            image_name=item["image_name"],
            extra_metadata={"excel_path": str(path)},
            ollama_host=ollama_host,
        )
        results.append(result)

    ok  = sum(1 for r in results if r.success)
    err = len(results) - ok
    logger.info(
        "process_all_flowcharts DONE: total=%d  ok=%d  fail=%d",
        len(results), ok, err,
    )
    return results
