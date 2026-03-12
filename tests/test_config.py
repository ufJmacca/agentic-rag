from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]


class SettingsParsingTests(unittest.TestCase):
    def test_from_env_uses_contract_defaults(self) -> None:
        # Arrange
        from financial_agentic_rag.config import AppSettings
        from financial_agentic_rag.contracts import FILINGS_CONTRACT_ID, FINANCE_CONTRACT_ID

        # Act
        with patch.dict(os.environ, {}, clear=True):
            settings = AppSettings.from_env()

        # Assert
        self.assertEqual("mock", settings.sql_backend)
        self.assertEqual("mock", settings.vector_backend)
        self.assertEqual("memory", settings.session_backend)
        self.assertEqual(50, settings.default_row_limit)
        self.assertEqual(200, settings.max_row_limit)
        self.assertEqual(8, settings.retrieval_top_k)
        self.assertEqual(12, settings.retrieval_max_excerpts)
        self.assertEqual("summary", settings.audit_mode)
        self.assertFalse(settings.debug)
        self.assertEqual(FINANCE_CONTRACT_ID, settings.finance_contract)
        self.assertEqual(FILINGS_CONTRACT_ID, settings.filings_contract)

    def test_from_env_parses_explicit_overrides(self) -> None:
        # Arrange
        from financial_agentic_rag.config import AppSettings

        env = {
            "FINANCIAL_AGENTIC_RAG_SQL_BACKEND": "bigquery",
            "FINANCIAL_AGENTIC_RAG_VECTOR_BACKEND": "vertex_ai_vector_search",
            "FINANCIAL_AGENTIC_RAG_SESSION_BACKEND": "vertex_session",
            "FINANCIAL_AGENTIC_RAG_DEFAULT_ROW_LIMIT": "25",
            "FINANCIAL_AGENTIC_RAG_MAX_ROW_LIMIT": "125",
            "FINANCIAL_AGENTIC_RAG_RETRIEVAL_TOP_K": "6",
            "FINANCIAL_AGENTIC_RAG_RETRIEVAL_MAX_EXCERPTS": "9",
            "FINANCIAL_AGENTIC_RAG_AUDIT_MODE": "full",
            "FINANCIAL_AGENTIC_RAG_DEBUG": "true",
        }

        # Act
        with patch.dict(os.environ, env, clear=True):
            settings = AppSettings.from_env()

        # Assert
        self.assertEqual("bigquery", settings.sql_backend)
        self.assertEqual("vertex_ai_vector_search", settings.vector_backend)
        self.assertEqual("vertex_session", settings.session_backend)
        self.assertEqual(25, settings.default_row_limit)
        self.assertEqual(125, settings.max_row_limit)
        self.assertEqual(6, settings.retrieval_top_k)
        self.assertEqual(9, settings.retrieval_max_excerpts)
        self.assertEqual("full", settings.audit_mode)
        self.assertTrue(settings.debug)

    def test_from_env_rejects_invalid_values_with_clear_errors(self) -> None:
        # Arrange
        from financial_agentic_rag.config import AppSettings

        # Act / Assert
        with self.subTest("invalid_backend"):
            with patch.dict(
                os.environ,
                {"FINANCIAL_AGENTIC_RAG_SQL_BACKEND": "snowflake"},
                clear=True,
            ):
                with self.assertRaisesRegex(ValueError, "sql_backend"):
                    AppSettings.from_env()

        with self.subTest("invalid_row_limits"):
            with patch.dict(
                os.environ,
                {
                    "FINANCIAL_AGENTIC_RAG_DEFAULT_ROW_LIMIT": "500",
                    "FINANCIAL_AGENTIC_RAG_MAX_ROW_LIMIT": "100",
                },
                clear=True,
            ):
                with self.assertRaisesRegex(ValueError, "default_row_limit"):
                    AppSettings.from_env()

        with self.subTest("invalid_contract"):
            with patch.dict(
                os.environ,
                {"FINANCIAL_AGENTIC_RAG_FINANCE_CONTRACT": "finance_v2"},
                clear=True,
            ):
                with self.assertRaisesRegex(ValueError, "finance_contract"):
                    AppSettings.from_env()

        with self.subTest("invalid_filings_contract"):
            with patch.dict(
                os.environ,
                {"FINANCIAL_AGENTIC_RAG_FILINGS_CONTRACT": "filings_v2"},
                clear=True,
            ):
                with self.assertRaisesRegex(ValueError, "filings_contract"):
                    AppSettings.from_env()


class ContractDocumentationTests(unittest.TestCase):
    def test_readme_and_env_example_document_stable_contracts(self) -> None:
        # Arrange
        required_snippets = [
            "finance_v1",
            "filings_v1",
            "FINANCIAL_AGENTIC_RAG_SQL_BACKEND",
            "FINANCIAL_AGENTIC_RAG_VECTOR_BACKEND",
            "FINANCIAL_AGENTIC_RAG_SESSION_BACKEND",
            "FINANCIAL_AGENTIC_RAG_DEFAULT_ROW_LIMIT",
            "FINANCIAL_AGENTIC_RAG_MAX_ROW_LIMIT",
            "FINANCIAL_AGENTIC_RAG_RETRIEVAL_TOP_K",
            "FINANCIAL_AGENTIC_RAG_RETRIEVAL_MAX_EXCERPTS",
            "FINANCIAL_AGENTIC_RAG_AUDIT_MODE",
            "FINANCIAL_AGENTIC_RAG_DEBUG",
            "FINANCIAL_AGENTIC_RAG_FINANCE_CONTRACT",
            "FINANCIAL_AGENTIC_RAG_FILINGS_CONTRACT",
            "FINANCIAL_AGENTIC_RAG_SQL_DSN",
            "FINANCIAL_AGENTIC_RAG_VECTOR_INDEX",
            "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_PROJECT",
            "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_LOCATION",
        ]
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")

        # Act
        missing_from_readme = [
            snippet for snippet in required_snippets if snippet not in readme
        ]
        missing_from_env_example = [
            snippet for snippet in required_snippets if snippet not in env_example
        ]

        # Assert
        self.assertEqual([], missing_from_readme)
        self.assertEqual([], missing_from_env_example)


if __name__ == "__main__":
    unittest.main()
