"""
tests/test_catalog.py — Unit tests for the Project Knowledge Catalog (PKC).

Covers:
  - catalog/models.py  : EntityType, make_entity_id, Entity.create, CatalogStatistics
  - catalog/extractors : PythonExtractor, MarkdownExtractor
  - catalog/store.py   : CatalogStore load, lookup, search, is_known
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest


# =============================================================================
# MODELS
# =============================================================================

class TestEntityType:
    def test_enum_values_are_strings(self):
        from catalog.models import EntityType
        for member in EntityType:
            assert isinstance(member.value, str)

    def test_expected_values_present(self):
        from catalog.models import EntityType
        required = {
            "service", "controller", "repository", "route",
            "database_table", "integration", "env_var",
            "module", "system", "business_feature",
        }
        actual = {m.value for m in EntityType}
        assert required.issubset(actual)


class TestMakeEntityId:
    def test_deterministic(self):
        from catalog.models import make_entity_id
        id1 = make_entity_id("service", "OrderService", "services/order.py")
        id2 = make_entity_id("service", "OrderService", "services/order.py")
        assert id1 == id2

    def test_different_types_differ(self):
        from catalog.models import make_entity_id
        a = make_entity_id("service",    "Foo", "bar.py")
        b = make_entity_id("controller", "Foo", "bar.py")
        assert a != b

    def test_different_names_differ(self):
        from catalog.models import make_entity_id
        a = make_entity_id("service", "Foo", "bar.py")
        b = make_entity_id("service", "Bar", "bar.py")
        assert a != b

    def test_length_is_12(self):
        from catalog.models import make_entity_id
        assert len(make_entity_id("service", "X", "y.py")) == 12

    def test_hex_characters_only(self):
        from catalog.models import make_entity_id
        eid = make_entity_id("route", "GET /api/orders", "routes.py")
        assert all(c in "0123456789abcdef" for c in eid)


class TestEntityCreate:
    def test_creates_entity(self):
        from catalog.models import Entity, EntityType
        e = Entity.create(
            name="OrderService",
            type=EntityType.SERVICE,
            source_file="services/order.py",
            source_line=10,
            description="Handles orders",
            confidence=0.95,
            discovered_by="TestExtractor",
        )
        assert e.name == "OrderService"
        assert e.type == EntityType.SERVICE
        assert e.source_file == "services/order.py"
        assert e.source_line == 10
        assert e.confidence == 0.95
        assert e.discovered_by == "TestExtractor"
        assert len(e.id) == 12

    def test_id_is_deterministic(self):
        from catalog.models import Entity, EntityType
        e1 = Entity.create(name="X", type=EntityType.SERVICE, source_file="f.py")
        e2 = Entity.create(name="X", type=EntityType.SERVICE, source_file="f.py")
        assert e1.id == e2.id

    def test_extra_kwargs_go_to_metadata(self):
        from catalog.models import Entity, EntityType
        e = Entity.create(
            name="GET /orders",
            type=EntityType.ROUTE,
            method="GET", path="/orders",
        )
        assert e.metadata.get("method") == "GET"
        assert e.metadata.get("path") == "/orders"

    def test_empty_source_file_becomes_none(self):
        from catalog.models import Entity, EntityType
        e = Entity.create(name="Foo", type=EntityType.MODULE)
        assert e.source_file is None


class TestCatalogStatistics:
    def test_counts_by_type(self):
        from catalog.models import Entity, EntityType, CatalogStatistics

        entities = [
            Entity.create(name="OrderService",  type=EntityType.SERVICE),
            Entity.create(name="ProductService", type=EntityType.SERVICE),
            Entity.create(name="GET /orders",   type=EntityType.ROUTE),
            Entity.create(name="orders",         type=EntityType.DATABASE_TABLE),
            Entity.create(name="DB_HOST",        type=EntityType.ENV_VAR),
        ]
        stats = CatalogStatistics.from_entities(entities, project_name="Test")
        assert stats.services        == 2
        assert stats.routes          == 1
        assert stats.database_tables == 1
        assert stats.env_vars        == 1
        assert stats.total_entities  == 5
        assert stats.project         == "Test"


# =============================================================================
# PYTHON EXTRACTOR
# =============================================================================

class TestPythonExtractor:
    def _run(self, source: str, tmp_path: Path) -> list:
        from catalog.extractors.python_extractor import PythonExtractor
        f = tmp_path / "test_module.py"
        f.write_text(textwrap.dedent(source), encoding="utf-8")
        extractor = PythonExtractor()
        return extractor.extract_safe(f)

    def test_extracts_service_class(self, tmp_path):
        entities = self._run("""
            class OrderService:
                pass
        """, tmp_path)
        names = [e.name for e in entities]
        assert "OrderService" in names

    def test_service_class_has_correct_type(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("""
            class PaymentService:
                pass
        """, tmp_path)
        svc = next(e for e in entities if e.name == "PaymentService")
        assert svc.type == EntityType.SERVICE

    def test_extracts_controller_class(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("""
            class OrderController:
                pass
        """, tmp_path)
        ctrl = next((e for e in entities if e.name == "OrderController"), None)
        assert ctrl is not None
        assert ctrl.type == EntityType.CONTROLLER

    def test_extracts_repository_class(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("""
            class OrderRepository:
                pass
        """, tmp_path)
        repo = next((e for e in entities if e.name == "OrderRepository"), None)
        assert repo is not None
        assert repo.type == EntityType.REPOSITORY

    def test_extracts_fastapi_route(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("""
            from fastapi import APIRouter
            router = APIRouter()

            @router.get("/api/v1/orders")
            async def list_orders():
                pass
        """, tmp_path)
        routes = [e for e in entities if e.type == EntityType.ROUTE]
        assert any("/api/v1/orders" in e.name for e in routes)

    def test_route_has_method_and_path_metadata(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("""
            @router.post("/api/v1/orders")
            async def create_order():
                pass
        """, tmp_path)
        route = next((e for e in entities if e.type == EntityType.ROUTE), None)
        assert route is not None
        assert route.metadata.get("method") == "POST"
        assert route.metadata.get("path") == "/api/v1/orders"

    def test_extracts_env_var(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("""
            import os
            DB_HOST = os.getenv("DATABASE_HOST", "localhost")
        """, tmp_path)
        env_vars = [e for e in entities if e.type == EntityType.ENV_VAR]
        assert any(e.name == "DATABASE_HOST" for e in env_vars)

    def test_extracts_sqlalchemy_table_name(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("""
            class Order(Base):
                __tablename__ = "orders"
        """, tmp_path)
        tables = [e for e in entities if e.type == EntityType.DATABASE_TABLE]
        assert any(e.name == "orders" for e in tables)

    def test_syntax_error_returns_empty(self, tmp_path):
        entities = self._run("def broken(", tmp_path)
        assert entities == []

    def test_entity_id_is_deterministic(self, tmp_path):
        entities1 = self._run("""
            class FooService:
                pass
        """, tmp_path)
        entities2 = self._run("""
            class FooService:
                pass
        """, tmp_path)
        ids1 = {e.id for e in entities1}
        ids2 = {e.id for e in entities2}
        assert ids1 == ids2


# =============================================================================
# MARKDOWN EXTRACTOR
# =============================================================================

class TestMarkdownExtractor:
    def _run(self, source: str, tmp_path: Path) -> list:
        from catalog.extractors.markdown_extractor import MarkdownExtractor
        f = tmp_path / "test_doc.md"
        f.write_text(textwrap.dedent(source), encoding="utf-8")
        extractor = MarkdownExtractor()
        return extractor.extract_safe(f)

    def test_h1_becomes_system(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("# Gift Shop POS System\n\nSome content.", tmp_path)
        systems = [e for e in entities if e.type == EntityType.SYSTEM]
        assert any("Gift Shop POS System" in e.name for e in systems)

    def test_h2_becomes_module(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("## Order Management\n\nContent.", tmp_path)
        modules = [e for e in entities if e.type == EntityType.MODULE]
        assert any("Order Management" in e.name for e in modules)

    def test_h3_becomes_business_feature(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("### Discount Calculation\n\nContent.", tmp_path)
        features = [e for e in entities if e.type == EntityType.BUSINESS_FEATURE]
        assert any("Discount Calculation" in e.name for e in features)

    def test_generic_headings_skipped(self, tmp_path):
        source = textwrap.dedent("""
            # Overview
            ## Setup
            ### Usage
        """)
        entities = self._run(source, tmp_path)
        names = {e.name.lower() for e in entities}
        assert "overview" not in names
        assert "setup" not in names
        assert "usage" not in names

    def test_http_endpoint_extracted(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("Call `GET /api/v1/orders` to list orders.", tmp_path)
        endpoints = [e for e in entities if e.type == EntityType.API_ENDPOINT]
        assert any("/api/v1/orders" in e.name for e in endpoints)

    def test_inline_code_service_extracted(self, tmp_path):
        from catalog.models import EntityType
        entities = self._run("The `OrderService` handles all order logic.", tmp_path)
        services = [e for e in entities if e.type == EntityType.SERVICE]
        assert any(e.name == "OrderService" for e in services)


# =============================================================================
# CATALOG STORE
# =============================================================================

class TestCatalogStore:
    """
    Tests use a temporary catalog_dir populated with synthetic JSON.
    No real build is required — the store is loaded from the temp dir.
    """

    def _make_store(self, tmp_path: Path, entities: list[dict]) -> object:
        from catalog.store import CatalogStore
        catalog_dir = tmp_path / "knowledge_catalog"
        catalog_dir.mkdir()

        # Write all entities into services.json (simple grouping for tests)
        (catalog_dir / "services.json").write_text(
            json.dumps(entities), encoding="utf-8"
        )
        # Write minimal manifest and statistics
        (catalog_dir / "manifest.json").write_text(
            json.dumps({"project_name": "Test", "build_time": "2026-01-01T00:00:00"}),
            encoding="utf-8",
        )
        (catalog_dir / "statistics.json").write_text(
            json.dumps({"total_entities": len(entities), "services": len(entities)}),
            encoding="utf-8",
        )

        store = CatalogStore(catalog_dir=catalog_dir)
        store.ensure_loaded()
        return store

    def _entity(self, name: str, etype: str = "service") -> dict:
        return {"id": f"test{name[:8]}", "name": name, "type": etype,
                "description": f"Test {name}", "confidence": 1.0, "discovered_by": "test"}

    def test_is_loaded_after_ensure(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        assert store.is_loaded()

    def test_is_not_empty_with_entities(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        assert not store.is_empty()

    def test_is_empty_with_no_entities(self, tmp_path):
        store = self._make_store(tmp_path, [])
        assert store.is_empty()

    def test_is_known_exact_match(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        assert store.is_known("OrderService")

    def test_is_known_case_insensitive(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        assert store.is_known("orderservice")

    def test_is_known_substring_match(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        assert store.is_known("Order")

    def test_is_known_unknown_entity(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        assert not store.is_known("SAPIntegration")

    def test_lookup_returns_matching_entity(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        results = store.lookup("OrderService")
        assert len(results) == 1
        assert results[0]["name"] == "OrderService"

    def test_lookup_returns_empty_for_unknown(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        results = store.lookup("NonExistent")
        assert results == []

    def test_lookup_by_type(self, tmp_path):
        store = self._make_store(tmp_path, [
            self._entity("OrderService",   "service"),
            self._entity("ProductService", "service"),
            self._entity("GET /orders",    "route"),
        ])
        services = store.lookup_by_type("service")
        assert len(services) == 2

    def test_search_by_name_substring(self, tmp_path):
        store = self._make_store(tmp_path, [
            self._entity("OrderService"),
            self._entity("OrderRepository"),
            self._entity("PaymentService"),
        ])
        results = store.search("Order")
        names = [r["name"] for r in results]
        assert "OrderService" in names
        assert "OrderRepository" in names
        assert "PaymentService" not in names

    def test_search_top_k_respected(self, tmp_path):
        entities = [self._entity(f"Service{i}") for i in range(10)]
        store = self._make_store(tmp_path, entities)
        results = store.search("Service", top_k=3)
        assert len(results) <= 3

    def test_statistics_loaded(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        stats = store.statistics()
        assert stats.get("total_entities", 0) >= 1

    def test_manifest_loaded(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        manifest = store.manifest()
        assert manifest.get("project_name") == "Test"

    def test_known_names_returns_set(self, tmp_path):
        store = self._make_store(tmp_path, [self._entity("OrderService")])
        names = store.known_names()
        assert isinstance(names, set)
        assert "orderservice" in names  # normalised to lowercase

    def test_empty_catalog_dir(self, tmp_path):
        from catalog.store import CatalogStore
        catalog_dir = tmp_path / "knowledge_catalog"
        catalog_dir.mkdir()
        store = CatalogStore(catalog_dir=catalog_dir)
        store.ensure_loaded()
        assert store.is_loaded()
        assert store.is_empty()

    def test_missing_catalog_dir(self, tmp_path):
        from catalog.store import CatalogStore
        store = CatalogStore(catalog_dir=tmp_path / "nonexistent")
        store.ensure_loaded()
        assert store.is_loaded()
        assert store.is_empty()

    def test_graph_returns_empty_dict_when_missing(self, tmp_path):
        store = self._make_store(tmp_path, [])
        g = store.graph("dependency")
        assert g == {"nodes": [], "edges": []}
