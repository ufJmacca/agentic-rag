from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
README_PATH = ROOT_DIR / "README.md"
PYPROJECT_PATH = ROOT_DIR / "pyproject.toml"
WORKFLOW_PATH = ROOT_DIR / ".github" / "workflows" / "ci.yml"


class DocumentationAndCiHandoffTests(unittest.TestCase):
    maxDiff = None

    def test_readme_covers_fixture_bootstrap_contracts_metrics_audit_and_deferrals(self) -> None:
        # Arrange
        readme_text = README_PATH.read_text(encoding="utf-8").lower()
        required_phrases = (
            "fixture bootstrap",
            "fresh checkout",
            "enterprise mode",
            "logical contract mapping",
            "supported metrics and formulas",
            "audit and debug behavior",
            "known v1 deferrals",
            "uv sync --dev",
            "uv run pytest",
            "uv run pytest tests/smoke/test_root_agent.py",
            "financial_agentic_rag_sql_backend=mock",
            "financial_agentic_rag_vector_backend=mock",
            "financial_agentic_rag_session_backend=memory",
            "financial_agentic_rag_sql_backend=bigquery",
            "financial_agentic_rag_vector_backend=vertex_ai_vector_search",
            "financial_agentic_rag_session_backend=vertex_session",
            "financial_agentic_rag_sql_dsn",
            "financial_agentic_rag_vector_index",
            "finance_v1",
            "filings_v1",
            "free cash flow = operating cash flow - capital expenditures",
            "gross margin = (revenue - cost of revenue) / revenue",
            "operating margin = operating income / revenue",
            "debt-to-equity = total debt / total equity",
            "working capital = current assets - current liabilities",
            "query hash",
            "sql_text",
            "include_debug",
            "examples/sql_only.json",
        )

        # Act
        missing_phrases = [
            phrase for phrase in required_phrases if phrase not in readme_text
        ]

        # Assert
        self.assertEqual([], missing_phrases)

    def test_pyproject_includes_pytest_for_documented_verification_stack(self) -> None:
        # Arrange
        pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
        dev_dependencies = pyproject["dependency-groups"]["dev"]

        # Act
        has_pytest = any(
            dependency.partition(">=")[0].partition("==")[0] == "pytest"
            for dependency in dev_dependencies
        )

        # Assert
        self.assertTrue(has_pytest)

    def test_ci_workflow_runs_quality_gates_and_root_agent_smoke_on_push_and_pull_request(
        self,
    ) -> None:
        # Arrange
        workflow_text = WORKFLOW_PATH.read_text(encoding="utf-8")
        required_snippets = (
            "push:",
            "pull_request:",
            "uv sync --dev",
            "uv run ruff check .",
            "uv run mypy financial_agentic_rag",
            "uv run pytest",
            "uv run pytest tests/smoke/test_root_agent.py",
            "FINANCIAL_AGENTIC_RAG_SQL_BACKEND: mock",
            "FINANCIAL_AGENTIC_RAG_VECTOR_BACKEND: mock",
            "FINANCIAL_AGENTIC_RAG_SESSION_BACKEND: memory",
        )

        # Act
        missing_snippets = [
            snippet for snippet in required_snippets if snippet not in workflow_text
        ]

        # Assert
        self.assertEqual([], missing_snippets)


if __name__ == "__main__":
    unittest.main()
