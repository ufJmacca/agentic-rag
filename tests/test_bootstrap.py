from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW_PATH = REPO_ROOT / ".github/workflows/ci.yml"


class BootstrapContractTests(unittest.TestCase):
    def test_required_bootstrap_files_exist(self) -> None:
        # Arrange
        required_paths = [
            ".python-version",
            ".gitignore",
            ".env.example",
            "README.md",
            "pyproject.toml",
            "uv.lock",
            ".github/workflows/ci.yml",
            "financial_agentic_rag/__init__.py",
            "financial_agentic_rag/agent.py",
        ]

        # Act
        missing_paths = [
            relative_path
            for relative_path in required_paths
            if not (REPO_ROOT / relative_path).exists()
        ]

        # Assert
        self.assertEqual([], missing_paths)

    def test_ci_workflow_runs_bootstrap_checks(self) -> None:
        # Arrange
        required_snippets = [
            "run: uv sync --dev",
            "run: uv run ruff check .",
            "run: uv run mypy financial_agentic_rag",
            "run: uv run pytest",
            "run: uv run pytest tests/smoke/test_root_agent.py -q",
        ]

        # Act
        workflow_definition = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
        snippet_positions = [workflow_definition.find(snippet) for snippet in required_snippets]

        # Assert
        self.assertNotIn(-1, snippet_positions)
        self.assertEqual(sorted(snippet_positions), snippet_positions)

    def test_uv_bootstrap_installs_and_imports_package(self) -> None:
        # Arrange
        sync_command = ["uv", "sync", "--dev"]
        import_script = "\n".join(
            [
                "import financial_agentic_rag",
                "from financial_agentic_rag.agent import root_agent",
                "assert financial_agentic_rag.root_agent is root_agent",
                "print(root_agent.name)",
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            run_command = [
                "uv",
                "run",
                "--project",
                str(REPO_ROOT),
                "--directory",
                temp_dir,
                "--no-sync",
                "python",
                "-c",
                import_script,
            ]

            # Act
            sync_result = subprocess.run(
                sync_command,
                cwd=REPO_ROOT,
                capture_output=True,
                check=False,
                text=True,
            )
            import_result = subprocess.run(
                run_command,
                cwd=REPO_ROOT,
                capture_output=True,
                check=False,
                text=True,
            )

        # Assert
        self.assertEqual(0, sync_result.returncode, sync_result.stderr or sync_result.stdout)
        self.assertEqual(0, import_result.returncode, import_result.stderr or import_result.stdout)
        self.assertEqual("financial_agentic_rag", import_result.stdout.strip())

    def test_root_agent_has_stable_name(self) -> None:
        # Arrange
        from financial_agentic_rag.agent import root_agent

        # Act
        agent_name = root_agent.name

        # Assert
        self.assertEqual("financial_agentic_rag", agent_name)


if __name__ == "__main__":
    unittest.main()
