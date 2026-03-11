# Financial Agentic RAG Analyst

This repository bootstraps the Python 3.11 `uv` project for a financial research
agent that will combine SQL-backed financial statement analysis with vector-backed
filing retrieval.

## Current Slice

This bootstrap slice provides:

- a minimal importable `financial_agentic_rag` package;
- a placeholder `root_agent` export for future ADK wiring;
- local `uv` commands for lint, type-checking, and tests;
- an initial GitHub Actions workflow that runs the same checks in CI.

## Getting Started

```bash
uv sync --dev
uv run python -c "import financial_agentic_rag; print(financial_agentic_rag.root_agent.name)"
```

## Developer Commands

```bash
uv run ruff check .
uv run mypy financial_agentic_rag
uv run python -m unittest discover -s tests -v
```

## Known Limitations

The package currently exposes a bootstrap `root_agent` placeholder rather than a
fully configured Google ADK agent. Retrieval, SQL orchestration, and A2UI payload
generation land in later slices.
