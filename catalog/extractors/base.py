"""catalog/extractors/base.py — Abstract base class for all entity extractors."""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

from catalog.models import Entity

logger = logging.getLogger("catalog")


class BaseExtractor(ABC):
    """
    Language-specific entity extractor.

    Subclasses implement `extract(file_path)` and declare
    `SUPPORTED_EXTENSIONS` as a tuple of lowercase dot-prefixed strings
    (e.g. `(".py",)` or `(".ts", ".tsx", ".js")`).
    """

    SUPPORTED_EXTENSIONS: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def can_extract(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS

    @abstractmethod
    def extract(self, file_path: Path) -> list[Entity]:
        """Extract entities from a single source file."""

    def extract_safe(self, file_path: Path) -> list[Entity]:
        """
        Wraps `extract()` with error handling — never raises.
        Returns an empty list on any exception and logs a warning.
        """
        try:
            return self.extract(file_path)
        except Exception as exc:
            logger.warning("[Catalog] %s failed on %s: %s", self.name, file_path.name, exc)
            return []
