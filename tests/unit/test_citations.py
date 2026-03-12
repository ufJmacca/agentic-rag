from __future__ import annotations

import unittest
from datetime import date

from financial_agentic_rag.adapters.vector_fixture import FilingChunk, FixtureVectorStoreAdapter


def build_chunk(
    *,
    chunk_id: str,
    company: str = "NVIDIA",
    filing_type: str = "10-Q",
    filing_date: date = date(2025, 11, 20),
    fiscal_period: str = "Q3 FY2026",
    section_name: str = "Management's Discussion and Analysis",
    source_uri: str = "gs://fixtures/filings/nvda/q3-fy2026-mdna#chunk-001",
    excerpt: str = "Management discussed margin drivers in detail.",
    keywords: tuple[str, ...] = ("margin", "drivers"),
    metadata_complete: bool = True,
    score: float = 0.0,
) -> FilingChunk:
    return FilingChunk(
        company=company,
        filing_type=filing_type,
        filing_date=filing_date,
        fiscal_period=fiscal_period,
        section_name=section_name,
        source_uri=source_uri,
        chunk_id=chunk_id,
        excerpt=excerpt,
        keywords=keywords,
        metadata_complete=metadata_complete,
        score=score,
    )


class SearchOnlyVectorAdapter:
    def __init__(self, results: tuple[FilingChunk, ...]) -> None:
        self.results = results

    def search(self, query: str, *, top_k: int = 8) -> tuple[FilingChunk, ...]:
        del query
        return self.results[:top_k]


class RetrievalCitationTests(unittest.TestCase):
    def test_drops_chunks_with_incomplete_metadata_from_citations(self) -> None:
        # Arrange
        from financial_agentic_rag.retrieval.models import RetrievalRequest
        from financial_agentic_rag.retrieval.service import RetrievalService

        service = RetrievalService(vector_store=FixtureVectorStoreAdapter())
        request = RetrievalRequest(
            query="Summarize the supply chain appendix.",
            company_filters=("NVIDIA",),
            period_filters=("Q2 FY2026",),
            top_k=2,
        )

        # Act
        result = service.retrieve(request)

        # Assert
        self.assertEqual(
            ("nvda-q2-fy2026-unknown-001",),
            tuple(hit.chunk_id for hit in result.hits),
        )
        self.assertEqual((), result.citations)
        self.assertEqual(("nvda-q2-fy2026-unknown-001",), result.dropped_chunk_ids)

    def test_drops_otherwise_relevant_chunks_with_blank_citation_fields(self) -> None:
        # Arrange
        from financial_agentic_rag.retrieval.models import RetrievalRequest
        from financial_agentic_rag.retrieval.service import RetrievalService

        adapter = SearchOnlyVectorAdapter(
            results=(
                build_chunk(
                    chunk_id="nvda-q3-fy2026-blank-source-001",
                    section_name=" ",
                    source_uri=" ",
                    excerpt="Management discussed margin drivers in detail.",
                    score=5.0,
                ),
                build_chunk(
                    chunk_id="nvda-q3-fy2026-valid-002",
                    source_uri="gs://fixtures/filings/nvda/q3-fy2026-results#chunk-002",
                    excerpt="Margin expanded on richer data center mix.",
                    score=4.0,
                ),
            )
        )
        service = RetrievalService(vector_store=adapter)
        request = RetrievalRequest(
            query="Explain NVIDIA margin drivers.",
            company_filters=("NVIDIA",),
            period_filters=("Q3 FY2026",),
            top_k=2,
        )

        # Act
        result = service.retrieve(request)

        # Assert
        self.assertEqual(
            (
                "nvda-q3-fy2026-blank-source-001",
                "nvda-q3-fy2026-valid-002",
            ),
            tuple(hit.chunk_id for hit in result.hits),
        )
        self.assertEqual(
            ("citation:nvda-q3-fy2026-valid-002",),
            tuple(citation.citation_id for citation in result.citations),
        )
        self.assertEqual(
            ("nvda-q3-fy2026-blank-source-001",),
            result.dropped_chunk_ids,
        )

    def test_builds_stable_citation_fields_from_fixture_metadata(self) -> None:
        # Arrange
        from financial_agentic_rag.retrieval.models import RetrievalRequest
        from financial_agentic_rag.retrieval.service import RetrievalService

        service = RetrievalService(vector_store=FixtureVectorStoreAdapter())
        request = RetrievalRequest(
            query="What drove NVIDIA margin expansion?",
            company_filters=("NVIDIA",),
            period_filters=("Q3 FY2026",),
            section_filters=("Management's Discussion and Analysis",),
            top_k=1,
        )

        # Act
        result = service.retrieve(request)

        # Assert
        self.assertEqual(1, len(result.citations))
        citation = result.citations[0]
        self.assertEqual("citation:nvda-q3-fy2026-mdna-margin-001", citation.citation_id)
        self.assertEqual("nvda-q3-fy2026-mdna-margin-001", citation.chunk_id)
        self.assertEqual("gs://fixtures/filings/nvda/q3-fy2026-mdna", citation.document_id)
        self.assertEqual("NVIDIA", citation.company)
        self.assertEqual("10-Q", citation.filing_type)
        self.assertEqual("Q3 FY2026", citation.fiscal_label)
        self.assertEqual("Management's Discussion and Analysis", citation.section_name)
        self.assertEqual("chunk-001", citation.locator)
        self.assertIn("Gross margin expanded", citation.excerpt)
        self.assertGreater(citation.score, 0.0)


if __name__ == "__main__":
    unittest.main()
