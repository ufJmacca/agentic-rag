from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from financial_agentic_rag.contracts import FILINGS_CONTRACT_ID

DEFAULT_VECTOR_FIXTURE_PATH = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "vector" / "catalog.json"
)


@dataclass(frozen=True, slots=True)
class FilingChunk:
    company: str
    filing_type: str
    filing_date: date
    fiscal_period: str
    section_name: str
    source_uri: str
    chunk_id: str
    excerpt: str
    keywords: tuple[str, ...]
    metadata_complete: bool = True
    score: float = 0.0


@dataclass(frozen=True, slots=True)
class VectorFixtureCatalog:
    chunks: tuple[FilingChunk, ...]


class FixtureVectorStoreAdapter:
    """Deterministic filing retrieval fixture for local and CI runs."""

    def __init__(self, fixture_path: Path | None = None) -> None:
        self.fixture_path = fixture_path or DEFAULT_VECTOR_FIXTURE_PATH
        self.catalog = load_vector_fixture_catalog(self.fixture_path)
        self.contract_id = FILINGS_CONTRACT_ID

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        fiscal_period: str | None = None,
        top_k: int = 8,
    ) -> tuple[FilingChunk, ...]:
        if top_k <= 0:
            return ()

        query_terms = _tokenize(query)
        if not query_terms:
            return ()

        normalized_company = _normalize_text(company) if company is not None else None
        normalized_period = _normalize_text(fiscal_period) if fiscal_period is not None else None

        ranked_results: list[FilingChunk] = []
        for chunk in self.catalog.chunks:
            chunk_terms = _tokenize(
                " ".join((chunk.company, chunk.section_name, chunk.excerpt, *chunk.keywords))
            )
            overlap = query_terms & chunk_terms
            if not overlap:
                continue

            score = float(len(overlap))
            if (
                normalized_company is not None
                and normalized_company == _normalize_text(chunk.company)
            ):
                score += 3.0
            if (
                normalized_period is not None
                and normalized_period == _normalize_text(chunk.fiscal_period)
            ):
                score += 2.0

            ranked_results.append(replace(chunk, score=score))

        ranked_results.sort(
            key=lambda chunk: (
                -chunk.score,
                -chunk.filing_date.toordinal(),
                chunk.chunk_id,
            )
        )
        return tuple(ranked_results[:top_k])


def load_vector_fixture_catalog(path: Path) -> VectorFixtureCatalog:
    raw_catalog = json.loads(path.read_text(encoding="utf-8"))
    catalog = _expect_mapping(raw_catalog, "vector fixture catalog")
    chunks = tuple(
        _parse_chunk(item) for item in _expect_list(catalog.get("chunks"), "vector chunks")
    )
    return VectorFixtureCatalog(chunks=chunks)


def _parse_chunk(value: object) -> FilingChunk:
    chunk = _expect_mapping(value, "filing chunk")
    keywords = tuple(
        _expect_str(item, "chunk keyword")
        for item in _expect_list(chunk.get("keywords"), "chunk keywords")
    )
    return FilingChunk(
        company=_expect_str(chunk.get("company"), "company"),
        filing_type=_expect_str(chunk.get("filing_type"), "filing_type"),
        filing_date=date.fromisoformat(_expect_str(chunk.get("filing_date"), "filing_date")),
        fiscal_period=_expect_str(chunk.get("fiscal_period"), "fiscal_period"),
        section_name=_expect_str(chunk.get("section_name"), "section_name"),
        source_uri=_expect_str(chunk.get("source_uri"), "source_uri"),
        chunk_id=_expect_str(chunk.get("chunk_id"), "chunk_id"),
        excerpt=_expect_str(chunk.get("excerpt"), "excerpt"),
        keywords=keywords,
        metadata_complete=_expect_bool(chunk.get("metadata_complete"), "metadata_complete"),
    )


def _expect_mapping(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object.")
    return value


def _expect_list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a JSON array.")
    return value


def _expect_str(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a string.")
    return value


def _expect_bool(value: object, context: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{context} must be a boolean.")
    return value


def _tokenize(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.lower()))


def _normalize_text(value: str) -> str:
    return " ".join(value.lower().split())


__all__ = ["FilingChunk", "FixtureVectorStoreAdapter", "VectorFixtureCatalog"]
