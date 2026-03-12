from __future__ import annotations

import json
import unittest
from datetime import date
from pathlib import Path

from financial_agentic_rag.retrieval.models import RetrievalCitation
from financial_agentic_rag.sql.executor import SqlExecutionResult, SqlResultRow

GOLDEN_DIR = Path(__file__).resolve().parent


def build_citations() -> tuple[RetrievalCitation, ...]:
    return (
        RetrievalCitation(
            citation_id="citation:nvda-q3-fy2026-mdna-margin-001",
            chunk_id="nvda-q3-fy2026-mdna-margin-001",
            document_id="gs://fixtures/filings/nvda/q3-fy2026-mdna",
            company="NVIDIA",
            filing_type="10-Q",
            filing_date=date(2025, 11, 20),
            fiscal_label="Q3 FY2026",
            section_name="Management's Discussion and Analysis",
            locator="chunk-001",
            excerpt=(
                "Gross margin expanded because product mix shifted toward data center "
                "platforms and pricing remained disciplined."
            ),
            score=8.0,
        ),
        RetrievalCitation(
            citation_id="citation:nvda-q3-fy2026-results-margin-002",
            chunk_id="nvda-q3-fy2026-results-margin-002",
            document_id="gs://fixtures/filings/nvda/q3-fy2026-results",
            company="NVIDIA",
            filing_type="10-Q",
            filing_date=date(2025, 11, 20),
            fiscal_label="Q3 FY2026",
            section_name="Results of Operations",
            locator="chunk-002",
            excerpt=(
                "Management described richer accelerator mix and software attach as "
                "contributors to margin performance."
            ),
            score=7.0,
        ),
    )


def build_hybrid_sql_result() -> SqlExecutionResult:
    return SqlExecutionResult(
        result_id="result_nvda_margin_trend",
        query_hash="hash_nvda_margin_trend",
        sql=(
            "SELECT fiscal_period, value FROM finance_v1.finance_facts "
            "WHERE company_id = 'nvda' AND metric_name = 'gross_margin_pct'"
        ),
        columns=(
            "company_id",
            "company_name",
            "ticker",
            "fiscal_period",
            "statement_basis",
            "metric_name",
            "value",
            "unit",
            "scale",
            "is_derived",
        ),
        units={"value": "percent"},
        currency=None,
        fiscal_labels=("Q2 FY2026", "Q3 FY2026"),
        rows=(
            SqlResultRow(
                row_id="result_nvda_margin_trend_row_001",
                values={
                    "company_id": "nvda",
                    "company_name": "NVIDIA Corporation",
                    "ticker": "NVDA",
                    "fiscal_period": "Q2 FY2026",
                    "statement_basis": "income_statement",
                    "metric_name": "gross_margin_pct",
                    "value": 76.3,
                    "unit": "percent",
                    "scale": "percentage_points",
                    "is_derived": False,
                },
            ),
            SqlResultRow(
                row_id="result_nvda_margin_trend_row_002",
                values={
                    "company_id": "nvda",
                    "company_name": "NVIDIA Corporation",
                    "ticker": "NVDA",
                    "fiscal_period": "Q3 FY2026",
                    "statement_basis": "income_statement",
                    "metric_name": "gross_margin_pct",
                    "value": 78.4,
                    "unit": "percent",
                    "scale": "percentage_points",
                    "is_derived": False,
                },
            ),
        ),
    )


def build_mismatch_sql_result() -> SqlExecutionResult:
    return SqlExecutionResult(
        result_id="result_nvda_margin_mismatch",
        query_hash="hash_nvda_margin_mismatch",
        sql=(
            "SELECT fiscal_period, value FROM finance_v1.finance_facts "
            "WHERE company_id = 'nvda' AND metric_name = 'gross_margin_pct'"
        ),
        columns=(
            "company_id",
            "company_name",
            "ticker",
            "fiscal_period",
            "statement_basis",
            "metric_name",
            "value",
            "unit",
            "scale",
            "is_derived",
        ),
        units={"value": "percent"},
        currency=None,
        fiscal_labels=("Q2 FY2026", "Q3 FY2026"),
        rows=(
            SqlResultRow(
                row_id="result_nvda_margin_mismatch_row_001",
                values={
                    "company_id": "nvda",
                    "company_name": "NVIDIA Corporation",
                    "ticker": "NVDA",
                    "fiscal_period": "Q2 FY2026",
                    "statement_basis": "income_statement",
                    "metric_name": "gross_margin_pct",
                    "value": 78.4,
                    "unit": "percent",
                    "scale": "percentage_points",
                    "is_derived": False,
                },
            ),
            SqlResultRow(
                row_id="result_nvda_margin_mismatch_row_002",
                values={
                    "company_id": "nvda",
                    "company_name": "NVIDIA Corporation",
                    "ticker": "NVDA",
                    "fiscal_period": "Q3 FY2026",
                    "statement_basis": "income_statement",
                    "metric_name": "gross_margin_pct",
                    "value": 75.0,
                    "unit": "percent",
                    "scale": "percentage_points",
                    "is_derived": False,
                },
            ),
        ),
    )


def _load_golden(name: str) -> dict[str, object]:
    return json.loads((GOLDEN_DIR / name).read_text(encoding="utf-8"))


def _strip_claim_ids(payload: dict[str, object]) -> dict[str, object]:
    normalized = json.loads(json.dumps(payload))
    for section in normalized["answer_sections"]:
        for claim in section["claims"]:
            claim.pop("claim_id", None)
    return normalized


class GroundedResponseGoldenTests(unittest.TestCase):
    maxDiff = None

    def test_response_payloads_match_goldens(self) -> None:
        # Arrange
        from financial_agentic_rag.synthesis.builder import ClaimDraft, build_grounded_response
        from financial_agentic_rag.synthesis.grounding import build_sql_cell_ref

        citations = build_citations()
        hybrid_sql = build_hybrid_sql_result()
        mismatch_sql = build_mismatch_sql_result()

        q2_ref = build_sql_cell_ref(hybrid_sql.result_id, hybrid_sql.rows[0].row_id, "value")
        q3_ref = build_sql_cell_ref(hybrid_sql.result_id, hybrid_sql.rows[1].row_id, "value")
        mismatch_q2_ref = build_sql_cell_ref(
            mismatch_sql.result_id,
            mismatch_sql.rows[0].row_id,
            "value",
        )
        mismatch_q3_ref = build_sql_cell_ref(
            mismatch_sql.result_id,
            mismatch_sql.rows[1].row_id,
            "value",
        )

        cases = {
            "sql_only_response.json": build_grounded_response(
                route="sql_only",
                sql_result=hybrid_sql,
                claim_drafts=(
                    ClaimDraft(
                        section="direct_answer",
                        kind="direct_answer",
                        text=(
                            "NVIDIA gross margin increased from 76.3 percent in Q2 FY2026 "
                            "to 78.4 percent in Q3 FY2026."
                        ),
                        sql_cell_refs=(q2_ref, q3_ref),
                    ),
                    ClaimDraft(
                        section="reported_facts",
                        kind="reported_fact",
                        text="Q3 FY2026 gross margin was 78.4 percent.",
                        sql_cell_refs=(q3_ref,),
                    ),
                    ClaimDraft(
                        section="calculated_metrics",
                        kind="calculated_metric",
                        text="Gross margin expanded by 2.1 percentage points quarter over quarter.",
                        sql_cell_refs=(q2_ref, q3_ref),
                    ),
                ),
            ),
            "hybrid_response.json": build_grounded_response(
                route="hybrid",
                sql_result=hybrid_sql,
                citations=citations,
                claim_drafts=(
                    ClaimDraft(
                        section="direct_answer",
                        kind="direct_answer",
                        text=(
                            "NVIDIA gross margin increased from 76.3 percent in Q2 FY2026 "
                            "to 78.4 percent in Q3 FY2026."
                        ),
                        sql_cell_refs=(q2_ref, q3_ref),
                    ),
                    ClaimDraft(
                        section="reported_facts",
                        kind="reported_fact",
                        text="Q3 FY2026 gross margin was 78.4 percent.",
                        sql_cell_refs=(q3_ref,),
                    ),
                    ClaimDraft(
                        section="reported_facts",
                        kind="reported_fact",
                        text=(
                            "Management cited richer accelerator mix, software attach, and "
                            "pricing discipline as margin supports."
                        ),
                        citation_ids=(
                            citations[0].citation_id,
                            citations[1].citation_id,
                        ),
                    ),
                    ClaimDraft(
                        section="calculated_metrics",
                        kind="calculated_metric",
                        text="Gross margin expanded by 2.1 percentage points quarter over quarter.",
                        sql_cell_refs=(q2_ref, q3_ref),
                    ),
                    ClaimDraft(
                        section="interpretation",
                        kind="interpretation",
                        text=(
                            "The higher reported margin is consistent with management's "
                            "discussion of richer mix and pricing discipline."
                        ),
                        inference=True,
                        citation_ids=(citations[0].citation_id, citations[1].citation_id),
                        sql_cell_refs=(q3_ref,),
                    ),
                ),
            ),
            "partial_response.json": build_grounded_response(
                route="hybrid",
                sql_result=hybrid_sql,
                citations=citations,
                claim_drafts=(
                    ClaimDraft(
                        section="direct_answer",
                        kind="direct_answer",
                        text=(
                            "NVIDIA gross margin increased from 76.3 percent in Q2 FY2026 "
                            "to 78.4 percent in Q3 FY2026."
                        ),
                        sql_cell_refs=(q2_ref, q3_ref),
                    ),
                    ClaimDraft(
                        section="reported_facts",
                        kind="reported_fact",
                        text=("Management cited richer accelerator mix and pricing discipline."),
                        citation_ids=(citations[0].citation_id,),
                    ),
                    ClaimDraft(
                        section="calculated_metrics",
                        kind="calculated_metric",
                        text="Gross margin expanded by 2.1 percentage points quarter over quarter.",
                        sql_cell_refs=(q2_ref, q3_ref),
                    ),
                    ClaimDraft(
                        section="interpretation",
                        kind="interpretation",
                        text=(
                            "Management's commentary explains the quarter-over-quarter "
                            "increase in gross margin."
                        ),
                        inference=True,
                        citation_ids=(citations[0].citation_id,),
                    ),
                ),
            ),
            "mismatch_response.json": build_grounded_response(
                route="hybrid",
                sql_result=mismatch_sql,
                citations=citations,
                claim_drafts=(
                    ClaimDraft(
                        section="direct_answer",
                        kind="direct_answer",
                        text=(
                            "NVIDIA gross margin declined from 78.4 percent in Q2 FY2026 "
                            "to 75.0 percent in Q3 FY2026."
                        ),
                        sql_cell_refs=(mismatch_q2_ref, mismatch_q3_ref),
                    ),
                    ClaimDraft(
                        section="reported_facts",
                        kind="reported_fact",
                        text=(
                            "Management said product mix and pricing discipline supported "
                            "margin expansion."
                        ),
                        citation_ids=(citations[0].citation_id,),
                    ),
                    ClaimDraft(
                        section="calculated_metrics",
                        kind="calculated_metric",
                        text=(
                            "Gross margin contracted by 3.4 percentage points quarter over quarter."
                        ),
                        sql_cell_refs=(mismatch_q2_ref, mismatch_q3_ref),
                    ),
                    ClaimDraft(
                        section="interpretation",
                        kind="interpretation",
                        text=(
                            "Management's commentary explains the quarter-over-quarter "
                            "increase in gross margin."
                        ),
                        inference=True,
                        citation_ids=(citations[0].citation_id,),
                        sql_cell_refs=(mismatch_q2_ref, mismatch_q3_ref),
                    ),
                ),
            ),
        }

        # Act / Assert
        for golden_name, actual_payload in cases.items():
            with self.subTest(golden_name=golden_name):
                self.assertEqual(
                    _load_golden(golden_name),
                    _strip_claim_ids(actual_payload),
                )


if __name__ == "__main__":
    unittest.main()
