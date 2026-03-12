from __future__ import annotations

from financial_agentic_rag.config import AppSettings

from .sql_enterprise import BigQuerySqlWarehouseAdapter
from .sql_fixture import FixtureSqlWarehouseAdapter
from .vector_enterprise import VertexAIVectorSearchAdapter
from .vector_fixture import FixtureVectorStoreAdapter


def create_sql_adapter(settings: AppSettings) -> object:
    if settings.sql_backend == "mock":
        return FixtureSqlWarehouseAdapter()
    if settings.sql_backend == "bigquery":
        return BigQuerySqlWarehouseAdapter.from_settings(settings)

    raise AssertionError(f"Unexpected SQL backend {settings.sql_backend!r}.")


def create_vector_adapter(settings: AppSettings) -> object:
    if settings.vector_backend == "mock":
        return FixtureVectorStoreAdapter()
    if settings.vector_backend == "vertex_ai_vector_search":
        return VertexAIVectorSearchAdapter.from_settings(settings)

    raise AssertionError(f"Unexpected vector backend {settings.vector_backend!r}.")


__all__ = ["create_sql_adapter", "create_vector_adapter"]
