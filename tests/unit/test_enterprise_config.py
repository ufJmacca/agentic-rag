from __future__ import annotations

import unittest


class EnterpriseConfigTests(unittest.TestCase):
    def test_factory_returns_enterprise_adapters_without_fixture_fallback(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.factory import create_sql_adapter, create_vector_adapter
        from financial_agentic_rag.adapters.sql_enterprise import BigQuerySqlWarehouseAdapter
        from financial_agentic_rag.adapters.vector_enterprise import (
            VertexAIVectorSearchAdapter,
        )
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

    def test_bigquery_backend_rejects_missing_invalid_and_unavailable_sources(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.factory import create_sql_adapter
        from financial_agentic_rag.config import AppSettings

        # Act / Assert
        with self.subTest("missing_dsn"):
            with self.assertRaisesRegex(ValueError, "FINANCIAL_AGENTIC_RAG_SQL_DSN"):
                create_sql_adapter(AppSettings(sql_backend="bigquery"))

        with self.subTest("invalid_dsn"):
            with self.assertRaisesRegex(ValueError, "bigquery://"):
                create_sql_adapter(
                    AppSettings(
                        sql_backend="bigquery",
                        sql_dsn="postgres://warehouse/finance",
                    )
                )

        with self.subTest("unavailable_source"):
            with self.assertRaisesRegex(LookupError, "finance_missing"):
                create_sql_adapter(
                    AppSettings(
                        sql_backend="bigquery",
                        sql_dsn="bigquery://demo-project.finance_missing",
                    )
                )

    def test_vertex_vector_backend_rejects_missing_invalid_and_unavailable_sources(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.factory import create_vector_adapter
        from financial_agentic_rag.config import AppSettings

        # Act / Assert
        with self.subTest("missing_index"):
            with self.assertRaisesRegex(ValueError, "FINANCIAL_AGENTIC_RAG_VECTOR_INDEX"):
                create_vector_adapter(
                    AppSettings(
                        vector_backend="vertex_ai_vector_search",
                        google_cloud_project="demo-project",
                        google_cloud_location="us-central1",
                    )
                )

        with self.subTest("invalid_index"):
            with self.assertRaisesRegex(ValueError, "projects/.*/indexes/"):
                create_vector_adapter(
                    AppSettings(
                        vector_backend="vertex_ai_vector_search",
                        vector_index="filings_v1",
                        google_cloud_project="demo-project",
                        google_cloud_location="us-central1",
                    )
                )

        with self.subTest("unavailable_source"):
            with self.assertRaisesRegex(LookupError, "missing_index"):
                create_vector_adapter(
                    AppSettings(
                        vector_backend="vertex_ai_vector_search",
                        vector_index=(
                            "projects/demo-project/locations/us-central1/indexes/missing_index"
                        ),
                        google_cloud_project="demo-project",
                        google_cloud_location="us-central1",
                    )
                )

    def test_vertex_session_backend_requires_gcp_context_and_uses_named_backend_when_valid(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.agent import RootAgent
        from financial_agentic_rag.config import AppSettings
        from financial_agentic_rag.models import AgentRequest

        agent = RootAgent(name="financial_agentic_rag", description="test agent")
        request = AgentRequest(question="Show Amazon operating income by segment.")

        # Act / Assert
        with self.subTest("missing_project"):
            with self.assertRaisesRegex(ValueError, "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_PROJECT"):
                agent.invoke(
                    request,
                    settings=AppSettings(
                        session_backend="vertex_session",
                        google_cloud_location="us-central1",
                    ),
                )

        with self.subTest("missing_location"):
            with self.assertRaisesRegex(ValueError, "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_LOCATION"):
                agent.invoke(
                    request,
                    settings=AppSettings(
                        session_backend="vertex_session",
                        google_cloud_project="demo-project",
                    ),
                )

        with self.subTest("valid_vertex_session"):
            response = agent.invoke(
                request,
                settings=AppSettings(
                    session_backend="vertex_session",
                    google_cloud_project="demo-project",
                    google_cloud_location="us-central1",
                ),
            )
            self.assertEqual("vertex_session", response["audit"]["session"]["backend"])


if __name__ == "__main__":
    unittest.main()
