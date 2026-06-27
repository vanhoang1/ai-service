"""
plugins/plugin_loader.py — Agent Plugin Loader (Phase 19).

Design contract:
  - Scan plugins/ directory for .py files (excluding __init__, plugin_loader, _* prefixed).
  - Import each file as a module.
  - Call module.register(registry) where registry = agents.capability_registry module.
  - Plugins call registry.register_implementation(...) to bind a handler to a capability.
  - Coordinator auto-discovers all registered capabilities via capability_registry.
  - Dropping a new plugin file → new capability available without coordinator changes.

Plugin contract (every plugin/*.py must implement):
    def register(registry) -> None:
        registry.register_implementation(
            capability_name="security_analysis",
            handler=security_analyst_node,   # LangGraph node function
            node_name="Security_Analyst",    # as it appears in the graph
            version="1.0",
            description="..."
        )
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

logger = logging.getLogger("plugin_loader")

# Default plugin directory (relative to this file's parent = project root)
_DEFAULT_PLUGIN_DIR = Path(__file__).parent


class PluginLoader:
    """
    Auto-discovering plugin loader.

    Usage:
        loader = PluginLoader()
        results = loader.load_all()
        # results = {"business": True, "technical": True, "security": False, ...}
    """

    def __init__(self, plugin_dir: str | Path = _DEFAULT_PLUGIN_DIR) -> None:
        self._plugin_dir = Path(plugin_dir).resolve()

    # ── Discovery ─────────────────────────────────────────────────────────────

    def discover(self) -> list[Path]:
        """
        Return list of plugin file paths found in plugin_dir.
        Excludes: __init__.py, plugin_loader.py, files starting with _
        """
        if not self._plugin_dir.exists():
            logger.warning("Plugin directory does not exist: %s", self._plugin_dir)
            return []

        excluded = {"__init__.py", "plugin_loader.py"}
        result = []
        for path in sorted(self._plugin_dir.glob("*.py")):
            if path.name in excluded or path.name.startswith("_"):
                continue
            result.append(path)

        logger.debug("Discovered %d plugins in %s", len(result), self._plugin_dir)
        return result

    # ── Loading ───────────────────────────────────────────────────────────────

    def load_one(self, plugin_path: Path) -> tuple[bool, str]:
        """
        Load a single plugin file and call its register() function.
        Returns (success, error_message).
        """
        from agents import capability_registry as registry

        plugin_name = plugin_path.stem
        module_name = f"plugins.{plugin_name}"

        try:
            spec = importlib.util.spec_from_file_location(module_name, plugin_path)
            if spec is None or spec.loader is None:
                return False, f"Cannot create spec for {plugin_path}"

            module: ModuleType = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)  # type: ignore[attr-defined]

            if not hasattr(module, "register"):
                return False, f"Plugin {plugin_name!r} has no register() function"

            module.register(registry)
            logger.info("Loaded plugin: %s", plugin_name)
            return True, ""

        except Exception as exc:
            logger.exception("Failed to load plugin %s: %s", plugin_name, exc)
            return False, str(exc)

    def load_all(self) -> dict[str, bool]:
        """
        Discover and load all plugins.
        Returns {plugin_name: success_bool}.
        """
        paths = self.discover()
        results: dict[str, bool] = {}
        for path in paths:
            ok, err = self.load_one(path)
            results[path.stem] = ok
            if not ok:
                logger.warning("Plugin %s failed: %s", path.stem, err)
        return results

    def reload_one(self, plugin_path: Path) -> tuple[bool, str]:
        """Re-load a single plugin (hot-reload for dev mode)."""
        module_name = f"plugins.{plugin_path.stem}"
        sys.modules.pop(module_name, None)
        return self.load_one(plugin_path)

    def status(self) -> dict[str, Any]:
        """Return discovery + implementation status for all plugins."""
        from agents.capability_registry import registry_summary
        paths   = self.discover()
        loaded  = {f"plugins.{p.stem}" for p in paths if f"plugins.{p.stem}" in sys.modules}
        cap_sum = registry_summary()

        return {
            "plugin_dir":       str(self._plugin_dir),
            "discovered":       [p.name for p in paths],
            "loaded":           [p.stem for p in paths if f"plugins.{p.stem}" in sys.modules],
            "capabilities":     cap_sum,
            "unimplemented":    [
                name for name, info in cap_sum.items() if not info["has_impl"]
            ],
        }


# =============================================================================
# MODULE-LEVEL SINGLETON
# =============================================================================

_loader_instance: Optional[PluginLoader] = None


def get_plugin_loader(plugin_dir: str | Path = _DEFAULT_PLUGIN_DIR) -> PluginLoader:
    global _loader_instance
    if _loader_instance is None:
        _loader_instance = PluginLoader(plugin_dir)
    return _loader_instance


def bootstrap_plugins(plugin_dir: str | Path = _DEFAULT_PLUGIN_DIR) -> dict[str, bool]:
    """
    Bootstrap all plugins at application startup.
    Called once from app.py or graphs.py after graph compilation.

    Returns {plugin_name: success_bool}.
    """
    loader  = get_plugin_loader(plugin_dir)
    results = loader.load_all()
    loaded  = sum(1 for ok in results.values() if ok)
    failed  = sum(1 for ok in results.values() if not ok)
    logger.info(
        "Plugin bootstrap complete: %d loaded, %d failed (dir=%s)",
        loaded, failed, plugin_dir,
    )
    return results
