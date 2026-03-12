# Financial Agentic RAG Analyst

This repository contains a Python 3.11 `uv` project for a financial research
agent built on Google ADK. The shipped fixture path combines SQL-backed
financial statement analysis with vector-backed filing retrieval and returns
contract-stable A2UI payloads plus audit metadata.

## Fixture Bootstrap

The documented local path is a fresh checkout running entirely in fixture mode.
It does not require live BigQuery, Vertex AI Vector Search, or Vertex session
infrastructure.

```bash
uv sync --dev
cp .env.example .env
export FINANCIAL_AGENTIC_RAG_SQL_BACKEND=mock
export FINANCIAL_AGENTIC_RAG_VECTOR_BACKEND=mock
export FINANCIAL_AGENTIC_RAG_SESSION_BACKEND=memory
uv run pytest tests/smoke/test_root_agent.py -q
uv run python - <<'PY'
from financial_agentic_rag.agent import root_agent
from financial_agentic_rag.models import AgentRequest

response = root_agent.invoke(
    AgentRequest(
        question="Show Nvidia gross margin trend and explain the biggest drivers.",
        session_id="readme-bootstrap",
    )
)
print(response["route"])
print(response["status"])
print(response["audit"]["session"]["backend"])
PY
```

Expected fixture-mode bootstrap result:

- `route` is `hybrid`
- `status` is `ok`
- `response["audit"]["session"]["backend"]` is `memory`

The verification stack used locally and in CI is:

```bash
uv run ruff check .
uv run mypy financial_agentic_rag
uv run pytest
uv run pytest tests/smoke/test_root_agent.py -q
```

## Enterprise Mode

Enterprise mode is explicit and never falls back to fixtures.

- `FINANCIAL_AGENTIC_RAG_SQL_BACKEND=bigquery`
- `FINANCIAL_AGENTIC_RAG_VECTOR_BACKEND=vertex_ai_vector_search`
- `FINANCIAL_AGENTIC_RAG_SESSION_BACKEND=vertex_session`
- `FINANCIAL_AGENTIC_RAG_SQL_DSN=bigquery://<project>.<dataset>`
- `FINANCIAL_AGENTIC_RAG_VECTOR_INDEX=projects/<project>/locations/<location>/indexes/<index>`
- `FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_PROJECT=<project>`
- `FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_LOCATION=<location>`

Fixture mode remains:

- `FINANCIAL_AGENTIC_RAG_SQL_BACKEND=mock`
- `FINANCIAL_AGENTIC_RAG_VECTOR_BACKEND=mock`
- `FINANCIAL_AGENTIC_RAG_SESSION_BACKEND=memory`

If enterprise mode is selected with missing or malformed source identifiers, the
agent raises a configuration error instead of silently switching to fixtures.

The full configuration surface parsed by
[`financial_agentic_rag/config.py`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/financial_agentic_rag/config.py)
is:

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

## Logical Contract Mapping

Later work should extend the existing contract IDs instead of inventing new
shapes. The source of truth for contract IDs and required fields is
[`financial_agentic_rag/contracts.py`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/financial_agentic_rag/contracts.py).

| Logical contract | Purpose | Fixture source | Runtime surface |
| --- | --- | --- | --- |
| `finance_v1` | SQL-backed financial facts, units, scaling, and derived-metric provenance | `tests/fixtures/sql/catalog.json` | SQL execution results, `response["a2ui"]`, and SQL audit provenance |
| `filings_v1` | Citation-ready filing excerpts and retrieval metadata | `tests/fixtures/vector/catalog.json` | `response["citations"]`, grounded narrative claims, and retrieval audit provenance |

Request defaults in
[`financial_agentic_rag/models.py`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/financial_agentic_rag/models.py)
pin both contract IDs, and the configuration layer rejects overrides that do
not match `finance_v1` and `filings_v1`.

## Supported Metrics And Formulas

Reported metrics resolved directly from fixture and warehouse facts:

- `revenue`
- `cost_of_revenue`
- `operating_income`
- `operating_cash_flow`
- `capital_expenditures`
- `short_term_debt`
- `long_term_debt`
- `total_debt`
- `total_equity`
- `inventory`
- `current_assets`
- `current_liabilities`
- `working_capital`
- `gross_margin_pct`

Derived metrics and formulas currently modeled in
[`financial_agentic_rag/metrics/derived.py`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/financial_agentic_rag/metrics/derived.py):

- `free cash flow = operating cash flow - capital expenditures`
- `gross margin = (revenue - cost of revenue) / revenue`
- `operating margin = operating income / revenue`
- `debt-to-equity = total debt / total equity`
- `working capital = current assets - current liabilities`
- `working capital change = current working capital - prior working capital`
- `YoY growth = (current - prior) / prior * 100`
- `QoQ growth = (current - prior) / prior * 100`
- `inventory vs revenue growth = inventory growth pct - revenue growth pct`

The metric registry also documents aliases such as `fcf`, `cogs`, `capex`,
`ebit`, and common equity or debt synonyms.

## Audit And Debug Behavior

Every response includes an `audit` payload with:

- route reason
- resolved companies and fiscal period labels
- selected metric definition
- retrieved chunk IDs
- SQL result IDs
- grounding index entries for citation IDs and SQL cell refs
- degradation flags
- measured timings
- session metadata
- query hash

Debugging behavior is gated by either `AgentRequest(include_debug=True)` or
`FINANCIAL_AGENTIC_RAG_DEBUG=true`.

- `query hash` is always present
- `sql_text` is omitted by default
- `sql_text` is included only when debug is enabled
- `include_debug` does not change routing; it only expands the audit payload

`FINANCIAL_AGENTIC_RAG_AUDIT_MODE` accepts `off`, `summary`, and `full`, but the
current v1 implementation always emits the summary audit surface above. That
setting is validated now for forward compatibility with a later audit-shaping
slice.

## Examples

The `examples/` directory contains fixture-backed request and response artifacts
for the required handoff scenarios:

- [`examples/sql_only.json`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/examples/sql_only.json)
- [`examples/vector_only.json`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/examples/vector_only.json)
- [`examples/hybrid.json`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/examples/hybrid.json)
- [`examples/clarification_required.json`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/examples/clarification_required.json)
- [`examples/unsupported.json`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/examples/unsupported.json)
- [`examples/mismatch.json`](/workspace/agentic-rag/.ai-native/worktrees/20260311T091140355466Z-financial-agentic-rag/far-10-docs-ci-hardening/examples/mismatch.json)

Each live example stores the exact request plus a normalized response payload
with deterministic zeroed timings. The mismatch example is a shipped contract
artifact sourced from the grounded-response golden fixture.

## Known V1 Deferrals

- The BigQuery adapter and Vertex AI Vector Search adapter validate naming and
  configuration shape, but they do not open live cloud connections in local or
  CI runs.
- `vertex_session` is a validated in-memory stub that preserves session backend
  labeling without implementing real Vertex-backed persistence.
- `FINANCIAL_AGENTIC_RAG_AUDIT_MODE` is parsed and validated, but it does not
  yet change the response payload shape.
- The mismatch handoff sample is kept as a contract-level example in
  `examples/mismatch.json` so downstream teams can build against the grounded
  response schema without depending on a separate end-to-end mismatch router.
