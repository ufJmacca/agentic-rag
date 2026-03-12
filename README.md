# Financial Agentic RAG Analyst

This repository bootstraps the Python 3.11 `uv` project for a financial research
agent that will combine SQL-backed financial statement analysis with vector-backed
filing retrieval.

## Current Slice

This contracts-and-settings slice provides:

- a minimal importable `financial_agentic_rag` package;
- a placeholder `root_agent` export for future ADK wiring;
- typed request and response models for the public agent contract;
- stable logical contract pins for `finance_v1` and `filings_v1`;
- env-driven runtime settings for backend selection, limits, and audit behavior;
- local `uv` commands for lint, type-checking, and tests;
- an initial GitHub Actions workflow that runs the same checks in CI.

## Stable Contracts

Later slices should implement against these logical contracts instead of inventing new
payload shapes:

- `finance_v1`: SQL-backed financial statement facts, period labels, units, scaling, and
  derived-metric provenance.
- `filings_v1`: vector-retrieved filing excerpts with citation metadata including company,
  filing type, filing date, fiscal period, section name, source URI, and chunk ID.

The code definitions live in `financial_agentic_rag/contracts.py`. Request and response
models in `financial_agentic_rag/models.py` pin to these contract IDs by default.

## Configuration

Required and supported environment variables are documented in `.env.example` and parsed by
`financial_agentic_rag/config.py`:

- `FINANCIAL_AGENTIC_RAG_SQL_BACKEND`
- `FINANCIAL_AGENTIC_RAG_VECTOR_BACKEND`
- `FINANCIAL_AGENTIC_RAG_SESSION_BACKEND`
- `FINANCIAL_AGENTIC_RAG_DEFAULT_ROW_LIMIT`
- `FINANCIAL_AGENTIC_RAG_MAX_ROW_LIMIT`
- `FINANCIAL_AGENTIC_RAG_RETRIEVAL_TOP_K`
- `FINANCIAL_AGENTIC_RAG_RETRIEVAL_MAX_EXCERPTS`
- `FINANCIAL_AGENTIC_RAG_AUDIT_MODE`
- `FINANCIAL_AGENTIC_RAG_DEBUG`
- `FINANCIAL_AGENTIC_RAG_FINANCE_CONTRACT`
- `FINANCIAL_AGENTIC_RAG_FILINGS_CONTRACT`
- `FINANCIAL_AGENTIC_RAG_SQL_DSN`
- `FINANCIAL_AGENTIC_RAG_VECTOR_INDEX`
- `FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_PROJECT`
- `FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_LOCATION`

Supported default backend values are:

- SQL: `mock` or `bigquery`
- vector: `mock` or `vertex_ai_vector_search`
- session: `memory` or `vertex_session`
- audit mode: `off`, `summary`, or `full`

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

The package now defines stable contracts and settings, but it still exposes a bootstrap
`root_agent` placeholder rather than a fully configured Google ADK agent. Retrieval, SQL
orchestration, execution, and answer synthesis land in later slices.
