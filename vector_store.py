"""
vector_store.py — Kho tri thức tĩnh (Local Knowledge Base) cho hệ thống RAG.

Chiến lược 2 collection:
  - business_collection   : Tài liệu nghiệp vụ (.txt, .md, .pdf)
  - source_code_collection: Mã nguồn hệ thống (.py, .js, .ts, .sql)

Mục tiêu chính: Giảm thiểu token khi Agent truy vấn bằng cách trả về
đúng ngữ cảnh cần thiết thay vì toàn bộ tài liệu.

Phụ thuộc (cài qua pip):
    pip install langchain langchain-community langchain-ollama chromadb pypdf
"""

import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import List, Optional

# ── LangChain core ────────────────────────────────────────────────────────────
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

# ── ChromaDB + Embeddings (Ollama local) ──────────────────────────────────────
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# ── Logging cơ bản ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("vector_store")

# kb_config must be imported before any path is resolved so that
# load_dotenv() has already run by the time get_kb_path() is called.
from kb_config import get_kb_path

# =============================================================================
# HẰNG SỐ CẤU HÌNH
# =============================================================================

# Backward-compat alias — evaluated once at import time after .env is loaded.
# New code should call kb_config.get_kb_path() directly for runtime resolution.
CHROMA_BASE_PATH = get_kb_path()

# Tên 3 collection chính
BUSINESS_COLLECTION  = "business_collection"
CODE_COLLECTION      = "source_code_collection"
TECHNICAL_COLLECTION = "technical_collection"   # generated documentation from kb_generator

# Thông số chunking — tài liệu nghiệp vụ
BUSINESS_CHUNK_SIZE = 1000
BUSINESS_CHUNK_OVERLAP = 100

# Thông số chunking — mã nguồn
CODE_CHUNK_SIZE = 800
CODE_CHUNK_OVERLAP = 50

# Ollama endpoint mặc định
OLLAMA_BASE_URL = "http://localhost:11434"

# Embedding model: dùng "bge-m3" nếu đã pull, fallback "nomic-embed-text"
EMBEDDING_MODEL = "bge-m3"

# Map phần mở rộng → Language enum của LangChain
# Lưu ý: langchain-text-splitters >= 1.x không có Language.SQL
# TypeScript có enum riêng (Language.TS) từ phiên bản mới
_LANGUAGE_MAP: dict[str, Language] = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".ts": Language.TS,
    # .sql không có enum riêng → dùng generic splitter (xem _make_code_splitter)
}

# Các phần mở rộng được hỗ trợ
BUSINESS_EXTENSIONS = {".txt", ".md", ".pdf"}
EXCEL_EXTENSIONS    = {".xlsx", ".xls"}
CODE_EXTENSIONS = {".py", ".js", ".ts", ".sql"}

# Parent-Child chunking config
PARENT_CHUNK_SIZE    = 1800   # Parent: đoạn lớn giàu ngữ cảnh cho LLM
PARENT_CHUNK_OVERLAP = 200
CHILD_CHUNK_SIZE     = 400    # Child: đoạn nhỏ cho Vector Search
CHILD_CHUNK_OVERLAP  = 50


# =============================================================================
# HÀM TIỆN ÍCH NỘI BỘ
# =============================================================================

def _load_text_file(file_path: Path) -> str:
    """Đọc file văn bản thuần với nhiều encoding khác nhau để tránh lỗi."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Không thể decode file: {file_path}")


def _load_pdf(file_path: Path) -> str:
    """Trích xuất toàn bộ văn bản từ file PDF, gắn nhãn số trang."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("Cài thêm: pip install pypdf") from exc

    reader = PdfReader(str(file_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Trang {i + 1}]\n{text.strip()}")
    return "\n\n".join(pages)


def _extract_title_from_markdown(content: str) -> Optional[str]:
    """Lấy tiêu đề đầu tiên (# Heading) từ nội dung Markdown nếu có."""
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return None


def _make_business_splitter() -> RecursiveCharacterTextSplitter:
    """Tạo bộ chia văn bản cho tài liệu nghiệp vụ."""
    return RecursiveCharacterTextSplitter(
        chunk_size=BUSINESS_CHUNK_SIZE,
        chunk_overlap=BUSINESS_CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,
    )


def _make_code_splitter(extension: str) -> RecursiveCharacterTextSplitter:
    """
    Tạo bộ chia mã nguồn theo cấu trúc logic của ngôn ngữ lập trình.
    Ưu tiên cắt theo ranh giới hàm/class thay vì cắt thô theo số ký tự.
    """
    lang = _LANGUAGE_MAP.get(extension.lower())
    if lang:
        # Dùng from_language để splitter biết cú pháp của ngôn ngữ
        return RecursiveCharacterTextSplitter.from_language(
            language=lang,
            chunk_size=CODE_CHUNK_SIZE,
            chunk_overlap=CODE_CHUNK_OVERLAP,
        )
    # Fallback cho các phần mở rộng không xác định
    logger.warning("Không có splitter riêng cho '%s', dùng splitter mặc định.", extension)
    return RecursiveCharacterTextSplitter(
        chunk_size=CODE_CHUNK_SIZE,
        chunk_overlap=CODE_CHUNK_OVERLAP,
    )


# =============================================================================
# CLASS CHÍNH: LocalKnowledgeBase
# =============================================================================

class LocalKnowledgeBase:
    """
    Kho tri thức tĩnh chạy hoàn toàn cục bộ (local).

    Quản lý 2 ChromaDB collection:
      1. business_collection   — tài liệu nghiệp vụ
      2. source_code_collection — mã nguồn hệ thống

    Sử dụng:
        kb = LocalKnowledgeBase()
        kb.ingest_business_docs("./data/business")
        kb.ingest_source_code("./data/source_code")
        results = kb.query_knowledge("business_collection", "chính sách đổi trả hàng")
    """

    def __init__(
        self,
        chroma_base_path: Optional[str] = None,
        embedding_model: str = EMBEDDING_MODEL,
        ollama_base_url: str = OLLAMA_BASE_URL,
    ) -> None:
        """
        Khởi tạo kết nối Ollama Embeddings và thiết lập đường dẫn ChromaDB.

        Args:
            chroma_base_path: Thư mục gốc lưu dữ liệu ChromaDB.
                              Mặc định: ./chroma_db cạnh file này.
            embedding_model:  Tên model embedding Ollama (vd: "bge-m3").
            ollama_base_url:  URL của Ollama server cục bộ.
        """
        # Thiết lập đường dẫn lưu trữ — always call get_kb_path() at init time
        # so that a runtime change to KB_CHROMA_PATH is reflected for new instances.
        self._base_path          = Path(chroma_base_path) if chroma_base_path else get_kb_path()
        self._business_db_path   = self._base_path / BUSINESS_COLLECTION
        self._code_db_path       = self._base_path / CODE_COLLECTION
        self._technical_db_path  = self._base_path / TECHNICAL_COLLECTION

        # Tạo thư mục nếu chưa có
        self._business_db_path.mkdir(parents=True, exist_ok=True)
        self._code_db_path.mkdir(parents=True, exist_ok=True)
        self._technical_db_path.mkdir(parents=True, exist_ok=True)

        logger.info("ChromaDB lưu tại: %s", self._base_path)

        # Khởi tạo embedding model qua Ollama
        logger.info("Kết nối Ollama Embeddings: model='%s' url='%s'", embedding_model, ollama_base_url)
        self._embeddings = OllamaEmbeddings(
            base_url=ollama_base_url,
            model=embedding_model,
        )

        # Lazy-init: store chỉ được tạo khi thực sự cần
        self._business_store:   Optional[Chroma] = None
        self._code_store:       Optional[Chroma] = None
        self._technical_store:  Optional[Chroma] = None

        # SQLite cho Parent-Child chunking: lưu parent docs
        self._parent_db_path = self._base_path / "parent_docs.db"
        self._parent_lock    = threading.Lock()
        self._init_parent_db()

    # ── Close / teardown ──────────────────────────────────────────────────────

    def close(self) -> None:
        """
        Null out all lazy-cached Chroma stores.

        Called by KBRegistry._teardown() before clearing chromadb's
        SharedSystemClient cache. After this call, no Python references to the
        Chroma store objects remain on this instance; chromadb can then fully
        release its SQLite file handles when the cache is cleared.
        """
        self._business_store  = None
        self._technical_store = None
        self._code_store      = None

    # ── Parent DB (SQLite) ────────────────────────────────────────────────────

    def _init_parent_db(self) -> None:
        with self._parent_connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS parent_docs (
                    id          TEXT PRIMARY KEY,
                    source      TEXT NOT NULL,
                    collection  TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    version     INTEGER NOT NULL DEFAULT 1,
                    updated_at  REAL NOT NULL
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_parent_source ON parent_docs (source)"
            )

    def _parent_connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._parent_db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _get_parent_content(self, parent_id: str) -> Optional[str]:
        with self._parent_lock, self._parent_connect() as conn:
            row = conn.execute(
                "SELECT content FROM parent_docs WHERE id = ?", (parent_id,)
            ).fetchone()
        return row["content"] if row else None

    def _delete_parents_by_source(self, source: str) -> int:
        with self._parent_lock, self._parent_connect() as conn:
            r = conn.execute("DELETE FROM parent_docs WHERE source = ?", (source,))
            return r.rowcount

    def _get_next_version(self, source_url: str, collection: str) -> int:
        """Tính version tiếp theo cho source_url trong ChromaDB."""
        store      = self._resolve_store(collection)
        collection_obj = store._collection
        try:
            results = collection_obj.get(
                where={"source": source_url},
                include=["metadatas"],
            )
            metadatas = results.get("metadatas", [])
            if not metadatas:
                return 1
            versions = [m.get("version", 0) for m in metadatas if m]
            return max(versions) + 1 if versions else 1
        except Exception:
            return 1

    # ── Lazy property: business store ────────────────────────────────────────

    @property
    def _get_business_store(self) -> Chroma:
        """Trả về business ChromaDB store, tạo mới nếu chưa khởi tạo."""
        if self._business_store is None:
            self._business_store = Chroma(
                collection_name=BUSINESS_COLLECTION,
                embedding_function=self._embeddings,
                persist_directory=str(self._business_db_path),
            )
            logger.debug("Business store khởi tạo tại: %s", self._business_db_path)
        return self._business_store

    # ── Lazy property: technical store (generated docs from kb_generator) ──────

    @property
    def _get_technical_store(self) -> Chroma:
        """Trả về technical_collection ChromaDB store (generated documentation)."""
        if self._technical_store is None:
            self._technical_store = Chroma(
                collection_name=TECHNICAL_COLLECTION,
                embedding_function=self._embeddings,
                persist_directory=str(self._technical_db_path),
            )
            logger.debug("Technical store khởi tạo tại: %s", self._technical_db_path)
        return self._technical_store

    # ── Lazy property: code store ─────────────────────────────────────────────

    @property
    def _get_code_store(self) -> Chroma:
        """Trả về source code ChromaDB store, tạo mới nếu chưa khởi tạo."""
        if self._code_store is None:
            self._code_store = Chroma(
                collection_name=CODE_COLLECTION,
                embedding_function=self._embeddings,
                persist_directory=str(self._code_db_path),
            )
            logger.debug("Code store khởi tạo tại: %s", self._code_db_path)
        return self._code_store

    # ── Hàm nội bộ: lấy store theo tên collection ────────────────────────────

    def _resolve_store(self, collection_name: str) -> Chroma:
        """
        Ánh xạ tên collection thành đối tượng Chroma tương ứng.
        Hỗ trợ tên đầy đủ hoặc tên tắt ('business', 'code').
        """
        name = collection_name.lower().strip()
        if name in (BUSINESS_COLLECTION, "business"):
            return self._get_business_store
        if name in (CODE_COLLECTION, "code", "source_code"):
            return self._get_code_store
        if name in (TECHNICAL_COLLECTION, "technical"):
            return self._get_technical_store
        raise ValueError(
            f"Collection '{collection_name}' không hợp lệ. "
            f"Chỉ chấp nhận: '{BUSINESS_COLLECTION}', '{CODE_COLLECTION}', "
            f"hoặc '{TECHNICAL_COLLECTION}'"
        )

    # =========================================================================
    # PHƯƠNG THỨC 2: ingest_business_docs
    # =========================================================================

    def ingest_business_docs(self, directory_path: str) -> dict:
        """
        Quét thư mục tài liệu nghiệp vụ, phân tách và lưu vào business_collection.

        Định dạng hỗ trợ: .txt, .md, .pdf
        Chunking: RecursiveCharacterTextSplitter (chunk_size=1000, overlap=100)
        Metadata lưu kèm: file_name, file_path, title (nếu là Markdown), chunk_index

        Args:
            directory_path: Đường dẫn thư mục chứa tài liệu nghiệp vụ.

        Returns:
            dict với các key: files_processed, files_skipped, total_chunks
        """
        base_dir = Path(directory_path)
        if not base_dir.is_dir():
            raise NotADirectoryError(f"Thư mục không tồn tại: {base_dir}")

        splitter = _make_business_splitter()
        files_processed = 0
        files_skipped = 0
        total_chunks = 0

        logger.info("=== Bắt đầu nạp tài liệu nghiệp vụ từ: %s ===", base_dir)

        # Duyệt đệ quy toàn bộ file trong thư mục
        for file_path in sorted(base_dir.rglob("*")):
            if not file_path.is_file():
                continue

            ext = file_path.suffix.lower()
            if ext not in BUSINESS_EXTENSIONS:
                continue  # Bỏ qua định dạng không hỗ trợ

            try:
                # Đọc nội dung thô theo định dạng
                if ext == ".pdf":
                    raw_text = _load_pdf(file_path)
                else:
                    raw_text = _load_text_file(file_path)

                if not raw_text.strip():
                    logger.warning("File rỗng, bỏ qua: %s", file_path.name)
                    files_skipped += 1
                    continue

                # Lấy tiêu đề từ Markdown (nếu có)
                title = None
                if ext == ".md":
                    title = _extract_title_from_markdown(raw_text)

                # Phân tách thành các chunk
                chunks = splitter.split_text(raw_text)
                if not chunks:
                    logger.warning("Không tạo được chunk từ: %s", file_path.name)
                    files_skipped += 1
                    continue

                # Tạo Document object với đầy đủ metadata
                documents: List[Document] = []
                for i, chunk_text in enumerate(chunks):
                    metadata = {
                        "source": str(file_path),
                        "file_name": file_path.name,
                        "file_type": ext,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "collection": BUSINESS_COLLECTION,
                    }
                    # Gắn thêm tiêu đề nếu tìm được
                    if title:
                        metadata["title"] = title

                    documents.append(Document(page_content=chunk_text, metadata=metadata))

                # Lưu vào ChromaDB
                self._get_business_store.add_documents(documents)
                files_processed += 1
                total_chunks += len(documents)
                logger.info(
                    "  [OK] %-40s → %d chunks", file_path.name, len(documents)
                )

            except Exception as exc:
                # Ghi log lỗi nhưng KHÔNG dừng toàn bộ tiến trình
                logger.error("  [SKIP] %s — Lỗi: %s", file_path.name, exc)
                files_skipped += 1
                continue

        summary = {
            "files_processed": files_processed,
            "files_skipped": files_skipped,
            "total_chunks": total_chunks,
        }
        logger.info(
            "=== Hoàn thành business_collection: %d file, %d chunk ===",
            files_processed,
            total_chunks,
        )
        return summary

    # =========================================================================
    # PHƯƠNG THỨC 3: ingest_source_code
    # =========================================================================

    def ingest_source_code(self, directory_path: str) -> dict:
        """
        Quét thư mục mã nguồn, phân tách theo cấu trúc ngôn ngữ và lưu vào
        source_code_collection.

        Định dạng hỗ trợ: .py, .js, .ts, .sql
        Chunking: RecursiveCharacterTextSplitter.from_language — tách theo
                  ranh giới hàm/class, KHÔNG cắt thô theo số ký tự.
        Metadata bắt buộc: file_path, file_name, language, chunk_index

        Args:
            directory_path: Đường dẫn thư mục chứa mã nguồn.

        Returns:
            dict với các key: files_processed, files_skipped, total_chunks
        """
        base_dir = Path(directory_path)
        if not base_dir.is_dir():
            raise NotADirectoryError(f"Thư mục không tồn tại: {base_dir}")

        files_processed = 0
        files_skipped = 0
        total_chunks = 0

        # Map phần mở rộng → tên ngôn ngữ hiển thị
        _LANG_DISPLAY = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".sql": "sql",
        }

        logger.info("=== Bắt đầu nạp mã nguồn từ: %s ===", base_dir)

        for file_path in sorted(base_dir.rglob("*")):
            if not file_path.is_file():
                continue

            ext = file_path.suffix.lower()
            if ext not in CODE_EXTENSIONS:
                continue

            # Bỏ qua thư mục node_modules và __pycache__
            if any(part in ("node_modules", "__pycache__", ".git", "dist", "build")
                   for part in file_path.parts):
                continue

            try:
                raw_text = _load_text_file(file_path)

                if not raw_text.strip():
                    logger.warning("File rỗng, bỏ qua: %s", file_path.name)
                    files_skipped += 1
                    continue

                # Dùng splitter ngôn ngữ cụ thể để tách theo hàm/class
                splitter = _make_code_splitter(ext)
                chunks = splitter.split_text(raw_text)

                if not chunks:
                    logger.warning("Không tạo được chunk từ: %s", file_path.name)
                    files_skipped += 1
                    continue

                language_name = _LANG_DISPLAY.get(ext, "unknown")

                documents: List[Document] = []
                for i, chunk_text in enumerate(chunks):
                    documents.append(
                        Document(
                            page_content=chunk_text,
                            metadata={
                                # Metadata bắt buộc theo yêu cầu thiết kế
                                "file_path": str(file_path),
                                "file_name": file_path.name,
                                "language": language_name,
                                "file_type": ext,
                                "chunk_index": i,
                                "total_chunks": len(chunks),
                                "collection": CODE_COLLECTION,
                            },
                        )
                    )

                # Lưu vào ChromaDB source_code_collection
                self._get_code_store.add_documents(documents)
                files_processed += 1
                total_chunks += len(documents)
                logger.info(
                    "  [OK] %-40s [%s] → %d chunks",
                    file_path.name,
                    language_name,
                    len(documents),
                )

            except Exception as exc:
                logger.error("  [SKIP] %s — Lỗi: %s", file_path.name, exc)
                files_skipped += 1
                continue

        summary = {
            "files_processed": files_processed,
            "files_skipped": files_skipped,
            "total_chunks": total_chunks,
        }
        logger.info(
            "=== Hoàn thành source_code_collection: %d file, %d chunk ===",
            files_processed,
            total_chunks,
        )
        return summary

    # =========================================================================
    # PHƯƠNG THỨC 4: query_knowledge
    # =========================================================================

    def query_knowledge(
        self,
        collection_name: str,
        query: str,
        top_k: int = 3,
    ) -> List[dict]:
        """
        Tìm kiếm ngữ nghĩa (semantic similarity search) trong một collection.

        Trả về danh sách các chunk phù hợp nhất kèm điểm tương đồng và metadata,
        giúp Agent chỉ tiêu thụ đúng lượng token cần thiết.

        Args:
            collection_name: Tên collection cần tìm kiếm
                             ('business_collection' hoặc 'source_code_collection').
            query:           Câu hỏi hoặc ngữ cảnh tìm kiếm từ Agent.
            top_k:           Số lượng chunk trả về (mặc định 3).

        Returns:
            List of dict, mỗi phần tử gồm:
                - "rank"     : thứ hạng (1-indexed)
                - "score"    : điểm tương đồng cosine (0.0–1.0, cao hơn = gần hơn)
                - "content"  : nội dung của chunk
                - "metadata" : dict metadata đầy đủ (file_name, chunk_index, ...)
        """
        if not query.strip():
            logger.warning("Query rỗng, trả về danh sách trống.")
            return []

        try:
            store = self._resolve_store(collection_name)

            # similarity_search_with_score trả về [(Document, score), ...]
            # Với ChromaDB: score là khoảng cách cosine (thấp hơn = gần hơn)
            raw_results = store.similarity_search_with_score(query, k=top_k)

            results = []
            for rank, (doc, distance) in enumerate(raw_results, start=1):
                # Normalize distance → similarity score (0–1, cao hơn = gần hơn).
                # Dùng 1/(1+d) thay vì 1-d để tránh giá trị âm với L2 distance.
                similarity = 1.0 / (1.0 + float(distance))

                results.append({
                    "rank": rank,
                    "score": round(similarity, 4),
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                })

            logger.info(
                "query_knowledge('%s', top_k=%d) → %d kết quả",
                collection_name,
                top_k,
                len(results),
            )
            return results

        except ValueError as exc:
            # Collection không tồn tại hoặc tên sai
            logger.error("Lỗi collection: %s", exc)
            raise
        except Exception as exc:
            logger.error(
                "Lỗi tìm kiếm trong collection '%s': %s", collection_name, exc
            )
            return []

    # =========================================================================
    # PHƯƠNG THỨC PHỤ TRỢ
    # =========================================================================

    # =========================================================================
    # PHƯƠNG THỨC HỖ TRỢ INCREMENTAL PIPELINE
    # =========================================================================

    def delete_file_chunks(self, file_path: str, collection_type: str) -> int:
        """
        Xóa tất cả chunks thuộc về một file cụ thể khỏi ChromaDB.
        Dùng trước khi re-ingest file đã thay đổi.

        Args:
            file_path:       Đường dẫn tuyệt đối của file cần xóa.
            collection_type: 'business' hoặc 'source_code'.

        Returns:
            Số chunks đã xóa.
        """
        store = self._resolve_store(collection_type)
        collection = store._collection
        path_str = str(Path(file_path))

        # Business docs dùng "source"; code docs dùng "file_path" — kiểm tra cả hai
        deleted = 0
        for key in ("source", "file_path"):
            try:
                results = collection.get(where={key: path_str})
                ids = results.get("ids", [])
                if ids:
                    collection.delete(ids=ids)
                    deleted += len(ids)
                    logger.info("Đã xóa %d chunks [%s=%s]", len(ids), key, Path(file_path).name)
            except Exception as exc:
                logger.debug("delete_file_chunks filter '%s': %s", key, exc)
        return deleted

    # =========================================================================
    # PHƯƠNG THỨC: ingest_generated_documents
    # Dùng bởi kb_generator — nhận pre-chunked docs với metadata đầy đủ
    # =========================================================================

    def ingest_generated_documents(self, chunks) -> int:
        """
        Embed pre-chunked generated documents from kb_generator into ChromaDB.

        Each chunk is a GeneratedChunk dataclass with:
          .content    — Markdown section text
          .collection — "business_collection" | "technical_collection"
          .metadata   — source_type, document_type, module, source_file, heading, …

        Before embedding, deletes any existing chunks with the same source_file + doc_file
        to avoid duplicates on regeneration.

        Returns:
            Total number of chunks embedded.
        """
        if not chunks:
            return 0

        # Group chunks by collection to batch per store
        by_collection: dict[str, list] = {}
        for chunk in chunks:
            col = chunk.collection or "technical_collection"
            by_collection.setdefault(col, []).append(chunk)

        total = 0
        for collection_name, col_chunks in by_collection.items():
            try:
                store = self._resolve_store(collection_name)
                chroma_col = store._collection

                # Delete stale chunks for source files being re-embedded
                source_files = {c.metadata.get("source_file", "") for c in col_chunks
                                if c.metadata.get("source_file")}
                doc_files    = {c.metadata.get("doc_file", "") for c in col_chunks
                                if c.metadata.get("doc_file")}
                for sf in source_files:
                    if not sf:
                        continue
                    try:
                        results = chroma_col.get(where={"source_file": sf})
                        ids = results.get("ids", [])
                        if ids:
                            chroma_col.delete(ids=ids)
                            logger.debug(
                                "ingest_generated_documents: deleted %d stale chunks "
                                "for source_file=%s", len(ids), Path(sf).name
                            )
                    except Exception:
                        pass
                for df in doc_files:
                    if not df:
                        continue
                    try:
                        results = chroma_col.get(where={"doc_file": df})
                        ids = results.get("ids", [])
                        if ids:
                            chroma_col.delete(ids=ids)
                    except Exception:
                        pass

                # Build LangChain Document objects
                documents = [
                    Document(
                        page_content=c.content,
                        metadata={
                            **c.metadata,
                            "collection": collection_name,
                        },
                    )
                    for c in col_chunks
                    if c.content.strip()
                ]

                if documents:
                    store.add_documents(documents)
                    total += len(documents)
                    logger.info(
                        "ingest_generated_documents: %d chunks → %s",
                        len(documents), collection_name,
                    )

            except Exception as exc:
                logger.error(
                    "ingest_generated_documents: error embedding into %s: %s",
                    collection_name, exc,
                )

        return total

    def ingest_single_file(
        self,
        file_path:           str,
        collection_type:     str,
        pre_cleaned_content: Optional[str] = None,
        extra_metadata:      Optional[dict] = None,
        use_parent_child:    bool           = False,
    ) -> int:
        """
        Nạp một file đơn lẻ vào ChromaDB — dùng cho incremental pipeline.

        Args:
            file_path:            Đường dẫn tuyệt đối.
            collection_type:      'business' hoặc 'source_code'.
            pre_cleaned_content:  Nội dung đã làm sạch (nếu None → đọc từ file).
            extra_metadata:       Metadata bổ sung: source_url, version, is_active...
            use_parent_child:     True → dùng Parent-Child chunking (child vào ChromaDB,
                                  parent vào SQLite để trả về ngữ cảnh đầy đủ cho LLM).

        Returns:
            Số chunks đã thêm. 0 nếu thất bại.
        """
        path = Path(file_path)
        ext  = path.suffix.lower()

        # Metadata versioning cơ bản
        now      = time.time()
        base_extra = {
            "source_url":  str(path),
            "version":     self._get_next_version(str(path), collection_type),
            "updated_at":  now,
            "is_active":   1,
        }
        if extra_metadata:
            base_extra.update(extra_metadata)

        try:
            if collection_type == "business":
                # ── Excel files: delegate to excel_processor ──────────────────
                if ext in EXCEL_EXTENSIONS:
                    from excel_processor import process_excel
                    wb_result = process_excel(path)
                    if not wb_result.documents:
                        logger.warning("ingest_single_file: Excel sem documents: %s", path.name)
                        return 0
                    # Gán version + extra_metadata vào mỗi document
                    for doc in wb_result.documents:
                        doc.metadata.update({
                            k: v for k, v in base_extra.items()
                            if k not in doc.metadata
                        })
                    self._get_business_store.add_documents(wb_result.documents)
                    logger.info(
                        "ingest_single_file [excel] v%d %s → %d chunks (%d sheets)",
                        base_extra.get("version", 1), path.name,
                        len(wb_result.documents), wb_result.total_sheets,
                    )
                    return len(wb_result.documents)

                if ext not in BUSINESS_EXTENSIONS:
                    return 0

                if pre_cleaned_content is not None:
                    raw = pre_cleaned_content
                else:
                    raw = _load_pdf(path) if ext == ".pdf" else _load_text_file(path)

                if not raw.strip():
                    return 0

                title  = _extract_title_from_markdown(raw) if ext == ".md" else None

                if use_parent_child:
                    return self._ingest_parent_child(
                        path, raw, collection_type, BUSINESS_COLLECTION,
                        base_extra, title=title
                    )

                chunks = _make_business_splitter().split_text(raw)
                docs   = [
                    Document(
                        page_content=c,
                        metadata={
                            "source":       str(path),
                            "file_name":    path.name,
                            "file_type":    ext,
                            "chunk_index":  i,
                            "total_chunks": len(chunks),
                            "collection":   BUSINESS_COLLECTION,
                            **({"title": title} if title else {}),
                            **base_extra,
                        },
                    )
                    for i, c in enumerate(chunks)
                ]
                self._get_business_store.add_documents(docs)

            elif collection_type == "source_code":
                if ext not in CODE_EXTENSIONS:
                    return 0
                if any(p in ("node_modules", "__pycache__", ".git", "dist", "build")
                       for p in path.parts):
                    return 0

                if pre_cleaned_content is not None:
                    raw = pre_cleaned_content
                else:
                    raw = _load_text_file(path)

                if not raw.strip():
                    return 0

                _LANG_DISPLAY = {
                    ".py": "python", ".js": "javascript",
                    ".ts": "typescript", ".sql": "sql",
                }

                if use_parent_child:
                    return self._ingest_parent_child(
                        path, raw, collection_type, CODE_COLLECTION, base_extra
                    )

                chunks = _make_code_splitter(ext).split_text(raw)
                docs   = [
                    Document(
                        page_content=c,
                        metadata={
                            "source":       str(path),
                            "file_path":    str(path),
                            "file_name":    path.name,
                            "language":     _LANG_DISPLAY.get(ext, "unknown"),
                            "file_type":    ext,
                            "chunk_index":  i,
                            "total_chunks": len(chunks),
                            "collection":   CODE_COLLECTION,
                            **base_extra,
                        },
                    )
                    for i, c in enumerate(chunks)
                ]
                self._get_code_store.add_documents(docs)
            else:
                raise ValueError(f"collection_type không hợp lệ: {collection_type}")

            logger.info(
                "ingest_single_file [%s] v%d %s → %d chunks",
                collection_type, base_extra["version"], path.name, len(docs),
            )
            return len(docs)

        except Exception as exc:
            logger.error("ingest_single_file thất bại [%s]: %s", path.name, exc)
            return 0

    def ingest_excel_documents(self, documents: "List[Document]") -> int:
        """
        Lưu List[Document] đã được xử lý bởi excel_processor vào business_collection.

        Dùng bởi upload API hoặc khi cần inject documents từ nguồn bên ngoài.
        Không chunk lại — documents đã được chunked sẵn.

        Returns: số documents đã lưu thành công.
        """
        if not documents:
            return 0
        try:
            self._get_business_store.add_documents(documents)
            logger.info("ingest_excel_documents: +%d documents vào business_collection", len(documents))
            return len(documents)
        except Exception as exc:
            logger.error("ingest_excel_documents thất bại: %s", exc)
            return 0

    def _ingest_parent_child(
        self,
        path:            Path,
        raw_text:        str,
        collection_type: str,
        chroma_collection: str,
        base_meta:       dict,
        title:           Optional[str] = None,
    ) -> int:
        """
        Parent-Child chunking:
          • Parent chunks (1800 chars) → lưu vào SQLite parent_docs
          • Child chunks  (400 chars)  → lưu vào ChromaDB với parent_id

        Khi query: vector search trả về child, lookup parent để lấy ngữ cảnh đầy đủ.
        """
        import uuid as _uuid

        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=PARENT_CHUNK_SIZE,
            chunk_overlap=PARENT_CHUNK_OVERLAP,
        )
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHILD_CHUNK_SIZE,
            chunk_overlap=CHILD_CHUNK_OVERLAP,
        )

        parent_texts = parent_splitter.split_text(raw_text)
        if not parent_texts:
            return 0

        store = self._resolve_store(collection_type)
        now   = time.time()
        total_children = 0

        # Xóa parent docs cũ của file này
        self._delete_parents_by_source(str(path))

        all_child_docs = []
        with self._parent_lock, self._parent_connect() as conn:
            for p_idx, parent_text in enumerate(parent_texts):
                parent_id = str(_uuid.uuid4())

                # Lưu parent vào SQLite
                conn.execute(
                    "INSERT INTO parent_docs (id, source, collection, content, version, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        parent_id, str(path), collection_type,
                        parent_text, base_meta.get("version", 1), now,
                    ),
                )

                # Tạo child chunks từ parent text
                child_texts = child_splitter.split_text(parent_text)
                for c_idx, child_text in enumerate(child_texts):
                    meta = {
                        "source":       str(path),
                        "file_name":    path.name,
                        "collection":   chroma_collection,
                        "parent_id":    parent_id,
                        "parent_index": p_idx,
                        "child_index":  c_idx,
                        "chunking_mode": "parent_child",
                        **base_meta,
                    }
                    if title:
                        meta["title"] = title
                    all_child_docs.append(Document(page_content=child_text, metadata=meta))

        if all_child_docs:
            store.add_documents(all_child_docs)
            total_children = len(all_child_docs)

        logger.info(
            "_ingest_parent_child %s → %d parents, %d children",
            path.name, len(parent_texts), total_children,
        )
        return total_children

    def query_knowledge_parent_context(
        self,
        collection_name: str,
        query:           str,
        top_k:           int = 3,
    ) -> List[dict]:
        """
        Parent-Child query: tìm child chunks phù hợp qua Vector Search,
        sau đó trả về nội dung PARENT (đoạn lớn, giàu ngữ cảnh) cho LLM.

        Nếu chunk không có parent (legacy data) → trả về child content như thường.
        """
        if not query.strip():
            return []

        try:
            store       = self._resolve_store(collection_name)
            raw_results = store.similarity_search_with_score(query, k=top_k)
            results     = []

            for rank, (doc, distance) in enumerate(raw_results, start=1):
                similarity = 1.0 / (1.0 + float(distance))
                parent_id  = doc.metadata.get("parent_id")

                if parent_id:
                    parent_content = self._get_parent_content(parent_id)
                    content = parent_content or doc.page_content
                    retrieval_mode = "parent_child"
                else:
                    content = doc.page_content
                    retrieval_mode = "direct"

                results.append({
                    "rank":           rank,
                    "score":          round(similarity, 4),
                    "content":        content,
                    "child_preview":  doc.page_content[:200],
                    "metadata":       {**doc.metadata, "retrieval_mode": retrieval_mode},
                })

            logger.info(
                "query_knowledge_parent_context('%s', top_k=%d) → %d kết quả",
                collection_name, top_k, len(results),
            )
            return results

        except Exception as exc:
            logger.error("query_knowledge_parent_context error: %s", exc)
            return []

    def collection_stats(self) -> dict:
        """Trả về số lượng document trong mỗi collection để kiểm tra nhanh."""
        stats = {}
        try:
            stats[BUSINESS_COLLECTION] = self._get_business_store._collection.count()
        except Exception as exc:
            stats[BUSINESS_COLLECTION] = f"Lỗi: {exc}"
        try:
            stats[CODE_COLLECTION] = self._get_code_store._collection.count()
        except Exception as exc:
            stats[CODE_COLLECTION] = f"Lỗi: {exc}"
        return stats

    def clear_collection(self, collection_name: str, batch_size: int = 500) -> None:
        """
        Xóa toàn bộ dữ liệu trong một collection theo từng batch.

        Phân trang để tránh OOM khi collection có 100K+ vectors.
        Trước đây dùng collection.get() không có limit → load toàn bộ IDs vào RAM.

        Cảnh báo: thao tác này không thể hoàn tác.
        """
        store = self._resolve_store(collection_name)
        chroma_coll = store._collection
        deleted_total = 0

        while True:
            # Chỉ lấy IDs, không include embeddings/documents để tiết kiệm RAM
            results = chroma_coll.get(limit=batch_size, include=[])
            ids = results.get("ids", [])
            if not ids:
                break
            chroma_coll.delete(ids=ids)
            deleted_total += len(ids)
            logger.info(
                "clear_collection [%s]: đã xóa %d vectors (batch %d)",
                collection_name, deleted_total, len(ids),
            )

        if deleted_total:
            logger.info("Đã xóa tổng %d documents khỏi collection '%s'",
                        deleted_total, collection_name)
        else:
            logger.info("Collection '%s' đã rỗng.", collection_name)

