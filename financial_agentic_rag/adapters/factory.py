from __future__ import annotations

from financial_agentic_rag.config import AppSettings

from .sql_fixture import FixtureSqlWarehouseAdapter
from .vector_fixture import FixtureVectorStoreAdapter


def create_sql_adapter(settings: AppSettings) -> FixtureSqlWarehouseAdapter:
    if settings.sql_backend == "mock":
        return FixtureSqlWarehouseAdapter()

    raise NotImplementedError(
        f"SQL backend {settings.sql_backend!r} is not implemented in this slice."
    )


def create_vector_adapter(settings: AppSettings) -> FixtureVectorStoreAdapter:
    if settings.vector_backend == "mock":
        return FixtureVectorStoreAdapter()

    raise NotImplementedError(
        f"Vector backend {settings.vector_backend!r} is not implemented in this slice."
    )


__all__ = ["create_sql_adapter", "create_vector_adapter"]
