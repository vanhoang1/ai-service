"""
kb_registry.py — Centralized LocalKnowledgeBase Registry.

Giải quyết SQLite Race Condition: trước đây experts.py, admin_subgraph.py,
và data_pipeline.py tự tạo LocalKnowledgeBase riêng biệt với threading.Lock()
độc lập nhưng đều ghi vào cùng parent_docs.db → "database is locked" + orphan chunks.

Giải pháp: Double-Checked Locking Singleton — toàn bộ process chỉ có 1 instance
LocalKnowledgeBase duy nhất, chia sẻ cùng SQLite connection pool và ChromaDB handle.
"""

import logging
import os
import threading
from typing import Optional

logger = logging.getLogger("kb_registry")

_registry_lock: threading.Lock = threading.Lock()
_kb_instance = None   # typed as Optional["LocalKnowledgeBase"] để tránh circular import


def get_kb_instance(
    embedding_model: str = "bge-m3",
    ollama_base_url: Optional[str] = None,
):
    """
    Singleton factory với Double-Checked Locking.

    Thread-safe: chỉ tạo một LocalKnowledgeBase duy nhất trên toàn bộ process,
    dù có bao nhiêu thread đồng thời gọi hàm này.

    Args:
        embedding_model: Tên Ollama embedding model.  Chỉ dùng lần khởi tạo đầu tiên.
        ollama_base_url: URL Ollama server.  Đọc từ env nếu None.

    Returns:
        LocalKnowledgeBase singleton.
    """
    global _kb_instance

    # First check — fast path, không cần lock
    if _kb_instance is not None:
        return _kb_instance

    # Acquire lock chỉ khi có khả năng cần khởi tạo
    with _registry_lock:
        # Second check — trong critical section, tránh race khi 2 thread cùng vào
        if _kb_instance is None:
            _url = (
                ollama_base_url
                or os.getenv("OLLAMA_API_BASE")
                or os.getenv("OLLAMA_BASE_URL")
                or "http://localhost:11434"
            )
            from vector_store import LocalKnowledgeBase
            logger.info(
                "kb_registry: khởi tạo LocalKnowledgeBase singleton "
                "(model=%s, ollama=%s)...",
                embedding_model, _url,
            )
            _kb_instance = LocalKnowledgeBase(
                embedding_model=embedding_model,
                ollama_base_url=_url,
            )
            logger.info("kb_registry: singleton ready — tất cả module dùng chung instance này")

    return _kb_instance


def reset_kb_instance() -> None:
    """
    Xóa singleton (chỉ dùng trong unit test để isolate giữa các test case).
    KHÔNG gọi trong production code.
    """
    global _kb_instance
    with _registry_lock:
        _kb_instance = None
    logger.warning("kb_registry: singleton reset (chỉ dùng trong test)")
