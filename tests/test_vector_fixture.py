from __future__ import annotations

import unittest
from dataclasses import asdict

from financial_agentic_rag.contracts import FILINGS_CONTRACT


class FixtureVectorStoreAdapterTests(unittest.TestCase):
    def test_search_company_scope_changes_top_ranked_chunk(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.vector_fixture import FixtureVectorStoreAdapter

        adapter = FixtureVectorStoreAdapter()

        # Act
        unscoped = adapter.search("margin", top_k=2)
        company_scoped = adapter.search("margin", company="NVIDIA", top_k=2)

        # Assert
        self.assertEqual("amzn-fy2025-risk-margin-004", unscoped[0].chunk_id)
        self.assertEqual("nvda-q3-fy2026-mdna-margin-001", company_scoped[0].chunk_id)
        self.assertNotEqual(unscoped[0].chunk_id, company_scoped[0].chunk_id)
        self.assertGreaterEqual(company_scoped[0].score, company_scoped[1].score)
        first_result = asdict(company_scoped[0])
        self.assertTrue(set(FILINGS_CONTRACT.required_fields).issubset(first_result))
        self.assertTrue(company_scoped[0].metadata_complete)

    def test_search_fiscal_period_scope_changes_ranked_chunk_within_company(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.vector_fixture import FixtureVectorStoreAdapter

        adapter = FixtureVectorStoreAdapter()

        # Act
        company_scoped = adapter.search("mix constraints", company="NVIDIA", top_k=3)
        period_scoped = adapter.search(
            "mix constraints",
            company="NVIDIA",
            fiscal_period="Q2 FY2026",
            top_k=3,
        )

        # Assert
        self.assertEqual("nvda-q3-fy2026-mdna-margin-001", company_scoped[0].chunk_id)
        self.assertEqual("nvda-q2-fy2026-unknown-001", period_scoped[0].chunk_id)
        self.assertNotEqual(company_scoped[0].chunk_id, period_scoped[0].chunk_id)
        self.assertEqual("Q2 FY2026", period_scoped[0].fiscal_period)

    def test_search_surfaces_missing_metadata_and_no_data_paths(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.vector_fixture import FixtureVectorStoreAdapter

        adapter = FixtureVectorStoreAdapter()

        # Act
        incomplete = adapter.search("supply chain appendix", company="NVIDIA", top_k=1)
        empty = adapter.search("interest coverage covenant breach", company="NVIDIA", top_k=3)

        # Assert
        self.assertEqual(1, len(incomplete))
        self.assertEqual("nvda-q2-fy2026-unknown-001", incomplete[0].chunk_id)
        self.assertFalse(incomplete[0].metadata_complete)
        self.assertEqual((), empty)


if __name__ == "__main__":
    unittest.main()
