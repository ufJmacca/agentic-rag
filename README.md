# Financial Agentic RAG Analyst

This repository contains a Python 3.11 `uv` project for a financial research
agent that combines SQL-backed financial statement analysis with vector-backed
filing retrieval.

## Current Slice

This slice provides:

- an importable `financial_agentic_rag.agent:root_agent` Google ADK `BaseAgent`
  entrypoint with a callable `invoke(...)` convenience flow backed by ADK
  `Runner`;
- request routing across `sql_only`, `vector_only`, `hybrid`, clarification, and
  unsupported paths;
- env-driven adapter selection for fixture backends and enterprise BigQuery /
  Vertex AI Vector Search stubs with explicit validation and no silent fixture fallback;
- memory-backed sessions by default, plus a validated `vertex_session` path for
  enterprise deployments;
- SQL-backed A2UI payload emission, vector-backed citations, and audit payloads
  that preserve route reasons, resolved entities, grounding indexes, timings, and
  query hashes;
- degraded hybrid behavior that returns `partial` responses with grounded remaining
  evidence when one source is unavailable.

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
uv run python - <<'PY'
from financial_agentic_rag.agent import root_agent
from financial_agentic_rag.models import AgentRequest

response = root_agent.invoke(
    AgentRequest(question="Show Nvidia gross margin trend and explain the biggest drivers.")
)
print(response["route"])
print(response["status"])
PY
```

## Developer Commands

```bash
uv run ruff check .
uv run mypy financial_agentic_rag
uv run python -m unittest discover -s tests -v
```

## Enterprise Configuration

The local and CI path uses fixture adapters by default:

- `FINANCIAL_AGENTIC_RAG_SQL_BACKEND=mock`
- `FINANCIAL_AGENTIC_RAG_VECTOR_BACKEND=mock`
- `FINANCIAL_AGENTIC_RAG_SESSION_BACKEND=memory`

Enterprise mode is explicit and never falls back to fixtures:

- BigQuery requires `FINANCIAL_AGENTIC_RAG_SQL_DSN=bigquery://<project>.<dataset>`
- Vertex AI Vector Search requires:
  `FINANCIAL_AGENTIC_RAG_VECTOR_INDEX=projects/<project>/locations/<location>/indexes/<index>`
- `vertex_session` requires both
  `FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_PROJECT` and
  `FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_LOCATION`

If enterprise mode is selected with missing, malformed, or unavailable source names,
the agent raises a clear configuration error instead of switching to fixtures.

## Audit Behavior

Every response includes an `audit` payload with:

- route reason and resolved entities;
- selected metric definition;
- retrieved chunk IDs and SQL result IDs;
- grounding index, degradation flags, timings, and query hash;
- full SQL text only when request debug is enabled.

## Known Limitations

The enterprise BigQuery and Vertex AI Vector Search integrations in this slice are
validated stubs. They enforce configuration shape and source naming, but they do not
establish real cloud connections inside local test runs.

The `vertex_session` path is also a validated local stub: it preserves the named
enterprise session mode and ADK session semantics for tests, while deferring real
Vertex-backed session persistence to a later slice.
