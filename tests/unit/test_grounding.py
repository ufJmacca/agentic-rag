from __future__ import annotations

import unittest
from datetime import date

from financial_agentic_rag.retrieval.models import RetrievalCitation
from financial_agentic_rag.sql.executor import SqlExecutionResult, SqlResultRow


def build_citation(
    *,
    citation_id: str = "citation:nvda-q3-fy2026-mdna-margin-001",
) -> RetrievalCitation:
    return RetrievalCitation(
        citation_id=citation_id,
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
    )


def build_sql_result() -> SqlExecutionResult:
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


def build_declining_sql_result() -> SqlExecutionResult:
    return SqlExecutionResult(
        result_id="result_nvda_margin_decline",
        query_hash="hash_nvda_margin_decline",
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
                row_id="result_nvda_margin_decline_row_001",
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
                row_id="result_nvda_margin_decline_row_002",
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


class GroundingValidatorTests(unittest.TestCase):
    def test_keeps_only_valid_grounding_refs_and_stabilizes_claim_ids(self) -> None:
        # Arrange
        from financial_agentic_rag.synthesis.builder import ClaimDraft, build_grounded_response
        from financial_agentic_rag.synthesis.grounding import build_sql_cell_ref

        sql_result = build_sql_result()
        citation = build_citation()
        value_ref = build_sql_cell_ref(
            sql_result.result_id,
            sql_result.rows[1].row_id,
            "value",
        )
        drafts = (
            ClaimDraft(
                section="reported_facts",
                kind="reported_fact",
                text="Q3 FY2026 gross margin was 78.4 percent.",
                sql_cell_refs=(value_ref, "sql:missing"),
                citation_ids=(citation.citation_id, "citation:missing"),
            ),
        )

        # Act
        first_response = build_grounded_response(
            route="hybrid",
            claim_drafts=drafts,
            sql_result=sql_result,
            citations=(citation,),
        )
        second_response = build_grounded_response(
            route="hybrid",
            claim_drafts=drafts,
            sql_result=sql_result,
            citations=(citation,),
        )

        # Assert
        first_claim = first_response["answer_sections"][0]["claims"][0]
        second_claim = second_response["answer_sections"][0]["claims"][0]
        self.assertEqual(first_claim["claim_id"], second_claim["claim_id"])
        self.assertEqual("reported_fact", first_claim["claim_kind"])
        self.assertFalse(first_claim["inference"])
        self.assertEqual(
            {
                "citation_ids": [citation.citation_id],
                "sql_cell_refs": [value_ref],
            },
            first_claim["grounding_refs"],
        )

    def test_downgrades_hybrid_interpretation_without_dual_grounding(self) -> None:
        # Arrange
        from financial_agentic_rag.synthesis.builder import ClaimDraft, build_grounded_response
        from financial_agentic_rag.synthesis.grounding import build_sql_cell_ref

        sql_result = build_sql_result()
        citation = build_citation()
        answer_ref = build_sql_cell_ref(
            sql_result.result_id,
            sql_result.rows[1].row_id,
            "value",
        )
        drafts = (
            ClaimDraft(
                section="direct_answer",
                kind="direct_answer",
                text="NVIDIA gross margin increased to 78.4 percent in Q3 FY2026.",
                sql_cell_refs=(answer_ref,),
            ),
            ClaimDraft(
                section="interpretation",
                kind="interpretation",
                text="Management linked the increase to richer data center mix.",
                inference=True,
                citation_ids=(citation.citation_id,),
            ),
        )

        # Act
        response = build_grounded_response(
            route="hybrid",
            claim_drafts=drafts,
            sql_result=sql_result,
            citations=(citation,),
        )

        # Assert
        sections_by_id = {
            section["section_id"]: section for section in response["answer_sections"]
        }
        self.assertEqual("partial", response["status"])
        self.assertNotIn("interpretation", sections_by_id)
        self.assertIn("limitations", sections_by_id)
        limitation_claim = sections_by_id["limitations"]["claims"][0]
        self.assertEqual("limitation", limitation_claim["claim_kind"])
        self.assertFalse(limitation_claim["inference"])
        self.assertEqual([citation.citation_id], limitation_claim["grounding_refs"]["citation_ids"])
        self.assertEqual(
            "Interpretation was withheld because the claim did not include both retrieval "
            "citations and SQL cell refs.",
            limitation_claim["text"],
        )

    def test_conflicting_hybrid_evidence_emits_grounded_mismatch_and_withholds_interpretation(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.synthesis.builder import ClaimDraft, build_grounded_response
        from financial_agentic_rag.synthesis.grounding import build_sql_cell_ref

        sql_result = build_declining_sql_result()
        citation = build_citation()
        q2_ref = build_sql_cell_ref(sql_result.result_id, sql_result.rows[0].row_id, "value")
        q3_ref = build_sql_cell_ref(sql_result.result_id, sql_result.rows[1].row_id, "value")
        unsupported_interpretation = (
            "Management's commentary explains a quarter-over-quarter increase in gross margin."
        )
        drafts = (
            ClaimDraft(
                section="direct_answer",
                kind="direct_answer",
                text=(
                    "NVIDIA gross margin declined from 78.4 percent in Q2 FY2026 "
                    "to 75.0 percent in Q3 FY2026."
                ),
                sql_cell_refs=(q2_ref, q3_ref),
            ),
            ClaimDraft(
                section="reported_facts",
                kind="reported_fact",
                text="Management said product mix and pricing discipline supported margin expansion.",
                citation_ids=(citation.citation_id,),
            ),
            ClaimDraft(
                section="calculated_metrics",
                kind="calculated_metric",
                text="Gross margin contracted by 3.4 percentage points quarter over quarter.",
                sql_cell_refs=(q2_ref, q3_ref),
            ),
            ClaimDraft(
                section="interpretation",
                kind="interpretation",
                text=unsupported_interpretation,
                inference=True,
                citation_ids=(citation.citation_id,),
                sql_cell_refs=(q2_ref, q3_ref),
            ),
        )

        # Act
        response = build_grounded_response(
            route="hybrid",
            claim_drafts=drafts,
            sql_result=sql_result,
            citations=(citation,),
        )

        # Assert
        sections_by_id = {
            section["section_id"]: section for section in response["answer_sections"]
        }
        self.assertEqual("ok", response["status"])
        self.assertNotIn("interpretation", sections_by_id)
        self.assertIn("mismatch", sections_by_id)
        mismatch_claim = sections_by_id["mismatch"]["claims"][0]
        self.assertEqual("mismatch", mismatch_claim["claim_kind"])
        self.assertTrue(mismatch_claim["inference"])
        self.assertEqual(
            {
                "citation_ids": [citation.citation_id],
                "sql_cell_refs": [q2_ref, q3_ref],
            },
            mismatch_claim["grounding_refs"],
        )
        self.assertEqual(
            "Management described margin expansion, but the SQL-backed gross margin "
            "declined over the same period.",
            mismatch_claim["text"],
        )
        all_claim_texts = [
            claim["text"]
            for section in response["answer_sections"]
            for claim in section["claims"]
        ]
        self.assertNotIn(unsupported_interpretation, all_claim_texts)

    def test_omits_ungrounded_claims_and_anchors_limitations_to_available_evidence(self) -> None:
        # Arrange
        from financial_agentic_rag.synthesis.builder import ClaimDraft, build_grounded_response
        from financial_agentic_rag.synthesis.grounding import build_sql_cell_ref

        sql_result = build_sql_result()
        value_ref = build_sql_cell_ref(
            sql_result.result_id,
            sql_result.rows[0].row_id,
            "value",
        )
        drafts = (
            ClaimDraft(
                section="direct_answer",
                kind="direct_answer",
                text="NVIDIA gross margin was 76.3 percent in Q2 FY2026.",
                sql_cell_refs=(value_ref,),
            ),
            ClaimDraft(
                section="reported_facts",
                kind="reported_fact",
                text="An unsupported extra claim should not survive validation.",
            ),
        )

        # Act
        response = build_grounded_response(
            route="sql_only",
            claim_drafts=drafts,
            sql_result=sql_result,
        )

        # Assert
        sections_by_id = {
            section["section_id"]: section for section in response["answer_sections"]
        }
        self.assertEqual("partial", response["status"])
        self.assertNotIn("reported_facts", sections_by_id)
        self.assertIn("limitations", sections_by_id)
        limitation_claim = sections_by_id["limitations"]["claims"][0]
        self.assertEqual([value_ref], limitation_claim["grounding_refs"]["sql_cell_refs"])
        self.assertEqual(
            "An ungrounded reported_fact claim was omitted.",
            limitation_claim["text"],
        )


if __name__ == "__main__":
    unittest.main()
