from __future__ import annotations

import unittest


class AdapterFactoryTests(unittest.TestCase):
    def test_factories_return_fixture_implementations_for_mock_backends(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.factory import create_sql_adapter, create_vector_adapter
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.adapters.vector_fixture import FixtureVectorStoreAdapter
        from financial_agentic_rag.config import AppSettings

        settings = AppSettings(sql_backend="mock", vector_backend="mock")

        # Act
        sql_adapter = create_sql_adapter(settings)
        vector_adapter = create_vector_adapter(settings)

        # Assert
        self.assertIsInstance(sql_adapter, FixtureSqlWarehouseAdapter)
        self.assertIsInstance(vector_adapter, FixtureVectorStoreAdapter)

    def test_factories_return_enterprise_implementations_for_configured_backends(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.factory import create_sql_adapter, create_vector_adapter
        from financial_agentic_rag.adapters.sql_enterprise import BigQuerySqlWarehouseAdapter
        from financial_agentic_rag.adapters.vector_enterprise import VertexAIVectorSearchAdapter
        from financial_agentic_rag.config import AppSettings

        settings = AppSettings(
            sql_backend="bigquery",
            vector_backend="vertex_ai_vector_search",
            sql_dsn="bigquery://demo-project.finance_v1",
            vector_index="projects/demo-project/locations/us-central1/indexes/filings_v1",
            google_cloud_project="demo-project",
            google_cloud_location="us-central1",
        )

        # Act
        sql_adapter = create_sql_adapter(settings)
        vector_adapter = create_vector_adapter(settings)

        # Assert
        self.assertIsInstance(sql_adapter, BigQuerySqlWarehouseAdapter)
        self.assertIsInstance(vector_adapter, VertexAIVectorSearchAdapter)


if __name__ == "__main__":
    unittest.main()
