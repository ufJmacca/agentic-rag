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

    def test_factories_reject_unimplemented_enterprise_backends(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.factory import create_sql_adapter, create_vector_adapter
        from financial_agentic_rag.config import AppSettings

        # Act / Assert
        with self.subTest("sql_backend"):
            with self.assertRaisesRegex(NotImplementedError, "bigquery"):
                create_sql_adapter(AppSettings(sql_backend="bigquery"))

        with self.subTest("vector_backend"):
            with self.assertRaisesRegex(NotImplementedError, "vertex_ai_vector_search"):
                create_vector_adapter(AppSettings(vector_backend="vertex_ai_vector_search"))


if __name__ == "__main__":
    unittest.main()
