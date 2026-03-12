from __future__ import annotations

import unittest
from datetime import date

from financial_agentic_rag.adapters.vector_fixture import FilingChunk, FixtureVectorStoreAdapter


def build_chunk(
    *,
    chunk_id: str,
    company: str,
    filing_type: str = "10-Q",
    filing_date: date = date(2025, 11, 20),
    fiscal_period: str = "Q3 FY2026",
    section_name: str = "Management's Discussion and Analysis",
    source_uri: str | None = None,
    excerpt: str = "Margin improved due to pricing discipline.",
    keywords: tuple[str, ...] = ("margin", "pricing", "discipline"),
    metadata_complete: bool = True,
    score: float = 0.0,
) -> FilingChunk:
    return FilingChunk(
        company=company,
        filing_type=filing_type,
        filing_date=filing_date,
        fiscal_period=fiscal_period,
        section_name=section_name,
        source_uri=source_uri or f"gs://fixtures/filings/{chunk_id}#locator",
        chunk_id=chunk_id,
        excerpt=excerpt,
        keywords=keywords,
        metadata_complete=metadata_complete,
        score=score,
    )


class ServerSideVectorAdapter:
    def __init__(self, results: tuple[FilingChunk, ...]) -> None:
        self.results = results
        self.requests: list[object] = []

    def search_with_filters(self, request: object) -> tuple[FilingChunk, ...]:
        self.requests.append(request)
        return self.results


class SearchOnlyVectorAdapter:
    def __init__(self, results: tuple[FilingChunk, ...]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, *, top_k: int = 8) -> tuple[FilingChunk, ...]:
        self.calls.append((query, top_k))
        return self.results[:top_k]


class RetrievalServiceTests(unittest.TestCase):
    def test_prefers_server_side_filtering_when_available(self) -> None:
        # Arrange
        from financial_agentic_rag.retrieval.models import RetrievalRequest
        from financial_agentic_rag.retrieval.service import RetrievalService

        chunk = build_chunk(
            chunk_id="nvda-q3-fy2026-results-margin-002",
            company="NVIDIA",
            filing_type="10-Q",
            fiscal_period="Q3 FY2026",
            section_name="Results of Operations",
            source_uri="gs://fixtures/filings/nvda/q3-fy2026-results#chunk-002",
            excerpt="Management described richer accelerator mix and software attach.",
            keywords=("margin", "accelerator", "mix", "software"),
        )
        adapter = ServerSideVectorAdapter(results=(chunk,))
        service = RetrievalService(vector_store=adapter)
        request = RetrievalRequest(
            query="Explain NVIDIA margin drivers from the latest quarter.",
            company_filters=("NVIDIA",),
            filing_filters=("10-Q",),
            period_filters=("Q3 FY2026",),
            section_filters=("Results of Operations",),
            top_k=2,
            index_name="filings-fixture",
        )

        # Act
        result = service.retrieve(request)

        # Assert
        self.assertEqual([request], adapter.requests)
        self.assertTrue(result.server_side_filters_applied)
        self.assertEqual(request, result.request)
        self.assertEqual(
            ("nvda-q3-fy2026-results-margin-002",),
            tuple(hit.chunk_id for hit in result.hits),
        )
        self.assertEqual(
            ("citation:nvda-q3-fy2026-results-margin-002",),
            tuple(citation.citation_id for citation in result.citations),
        )

    def test_post_filters_and_reranks_when_server_side_filtering_is_unavailable(self) -> None:
        # Arrange
        from financial_agentic_rag.retrieval.models import RetrievalRequest
        from financial_agentic_rag.retrieval.service import RetrievalService

        adapter = SearchOnlyVectorAdapter(
            results=(
                build_chunk(
                    chunk_id="amzn-q3-fy2026-margin-004",
                    company="Amazon",
                    filing_date=date(2025, 10, 31),
                    fiscal_period="Q3 FY2026",
                    source_uri="gs://fixtures/filings/amzn/q3-fy2026-mdna#chunk-004",
                    excerpt="Latest quarter margin drivers came from retail logistics.",
                    keywords=("latest", "quarter", "margin", "drivers", "logistics"),
                    score=2.0,
                ),
                build_chunk(
                    chunk_id="nvda-q2-fy2026-margin-001",
                    company="NVIDIA",
                    filing_date=date(2025, 8, 21),
                    fiscal_period="Q2 FY2026",
                    source_uri="gs://fixtures/filings/nvda/q2-fy2026-mdna#chunk-001",
                    excerpt="Margin drivers centered on Blackwell supply.",
                    keywords=("margin", "drivers", "blackwell", "supply"),
                    score=1.0,
                ),
                build_chunk(
                    chunk_id="nvda-q3-fy2026-margin-002",
                    company="NVIDIA",
                    filing_date=date(2025, 11, 20),
                    fiscal_period="Q3 FY2026",
                    source_uri="gs://fixtures/filings/nvda/q3-fy2026-mdna#chunk-002",
                    excerpt="Margin drivers improved with data center mix.",
                    keywords=("margin", "drivers", "data", "center", "mix"),
                    score=1.0,
                ),
            )
        )
        service = RetrievalService(vector_store=adapter)
        request = RetrievalRequest(
            query="Explain the latest quarter margin drivers.",
            company_filters=("NVIDIA",),
            period_filters=("Q3 FY2026",),
            top_k=2,
        )

        # Act
        result = service.retrieve(request)

        # Assert
        self.assertFalse(result.server_side_filters_applied)
        self.assertEqual(
            [("Explain the latest quarter margin drivers.", 8)],
            adapter.calls,
        )
        self.assertEqual(
            (
                "nvda-q3-fy2026-margin-002",
                "amzn-q3-fy2026-margin-004",
            ),
            tuple(hit.chunk_id for hit in result.hits),
        )
        self.assertGreater(result.hits[0].score, result.hits[1].score)

    def test_retrieves_fixture_backed_hybrid_evidence_with_deterministic_order(self) -> None:
        # Arrange
        from financial_agentic_rag.retrieval.models import RetrievalRequest
        from financial_agentic_rag.retrieval.service import RetrievalService

        service = RetrievalService(vector_store=FixtureVectorStoreAdapter())
        request = RetrievalRequest(
            query=(
                "Show NVIDIA gross margin trend and explain the major drivers "
                "management discussed."
            ),
            company_filters=("NVIDIA",),
            filing_filters=("10-Q",),
            period_filters=("Q3 FY2026",),
            top_k=2,
        )

        # Act
        result = service.retrieve(request)

        # Assert
        self.assertEqual(
            (
                "nvda-q3-fy2026-mdna-margin-001",
                "nvda-q3-fy2026-results-margin-002",
            ),
            tuple(hit.chunk_id for hit in result.hits),
        )
        self.assertEqual(
            (
                "citation:nvda-q3-fy2026-mdna-margin-001",
                "citation:nvda-q3-fy2026-results-margin-002",
            ),
            tuple(citation.citation_id for citation in result.citations),
        )
        self.assertTrue(
            all(
                citation.document_id.startswith("gs://fixtures/filings/nvda/")
                for citation in result.citations
            )
        )


if __name__ == "__main__":
    unittest.main()
