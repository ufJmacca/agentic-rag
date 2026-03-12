from __future__ import annotations

import inspect
from collections.abc import Iterable
from datetime import date

from .models import RetrievalCitation, RetrievalHit, RetrievalRequest, RetrievalResult
from .rerank import filter_hits, rerank_hits


class RetrievalService:
    def __init__(self, *, vector_store: object, overfetch_factor: int = 4) -> None:
        self.vector_store = vector_store
        self.overfetch_factor = overfetch_factor

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        raw_hits, applied_filters = self._search(request)
        normalized_hits = tuple(self._build_hit(raw_hit) for raw_hit in raw_hits)
        filtered_hits = filter_hits(normalized_hits, request)
        ranked_hits = rerank_hits(filtered_hits, request)[: request.top_k]

        citations: list[RetrievalCitation] = []
        dropped_chunk_ids: list[str] = []
        for hit in ranked_hits:
            if self._is_citable(hit):
                citations.append(self._build_citation(hit))
                continue
            dropped_chunk_ids.append(hit.chunk_id)

        return RetrievalResult(
            request=request,
            hits=ranked_hits,
            citations=tuple(citations),
            dropped_chunk_ids=tuple(dropped_chunk_ids),
            server_side_filters_applied=bool(applied_filters),
        )

    def _search(self, request: RetrievalRequest) -> tuple[tuple[object, ...], frozenset[str]]:
        search_with_filters = getattr(self.vector_store, "search_with_filters", None)
        if callable(search_with_filters):
            requested_filters = frozenset(_iter_requested_filters(request))
            results = tuple(search_with_filters(request))
            return results, requested_filters

        search = getattr(self.vector_store, "search", None)
        if not callable(search):
            raise TypeError("vector_store must define search() or search_with_filters().")

        signature = inspect.signature(search)
        parameters = signature.parameters
        requested_filters = frozenset(_iter_requested_filters(request))
        applied_filters: set[str] = set()
        kwargs: dict[str, object] = {}

        if "company" in parameters and len(request.company_filters) == 1:
            kwargs["company"] = request.company_filters[0]
            applied_filters.add("company")
        if "fiscal_period" in parameters and len(request.period_filters) == 1:
            kwargs["fiscal_period"] = request.period_filters[0]
            applied_filters.add("period")
        if "filing_type" in parameters and len(request.filing_filters) == 1:
            kwargs["filing_type"] = request.filing_filters[0]
            applied_filters.add("filing")
        if "section_name" in parameters and len(request.section_filters) == 1:
            kwargs["section_name"] = request.section_filters[0]
            applied_filters.add("section")
        if "index_name" in parameters and request.index_name is not None:
            kwargs["index_name"] = request.index_name
            applied_filters.add("index")

        requested_top_k = request.top_k
        if requested_filters - applied_filters:
            requested_top_k *= self.overfetch_factor

        if "top_k" in parameters:
            kwargs["top_k"] = requested_top_k

        results = tuple(search(request.query, **kwargs))
        return results, frozenset(applied_filters)

    def _build_hit(self, raw_hit: object) -> RetrievalHit:
        chunk_id = _expect_str_attr(raw_hit, "chunk_id")
        source_uri = _read_str_attr(raw_hit, "source_uri")
        document_id, locator = _split_locator(source_uri, fallback_locator=chunk_id)
        return RetrievalHit(
            chunk_id=chunk_id,
            document_id=document_id,
            company=_expect_str_attr(raw_hit, "company"),
            filing_type=_expect_str_attr(raw_hit, "filing_type"),
            filing_date=_expect_date_attr(raw_hit, "filing_date"),
            fiscal_label=_expect_str_attr(raw_hit, "fiscal_period"),
            section_name=_read_str_attr(raw_hit, "section_name"),
            locator=locator,
            excerpt=_read_str_attr(raw_hit, "excerpt"),
            score=float(getattr(raw_hit, "score", 0.0)),
            metadata_complete=bool(getattr(raw_hit, "metadata_complete", True)),
            source_uri=source_uri,
        )

    def _build_citation(self, hit: RetrievalHit) -> RetrievalCitation:
        return RetrievalCitation(
            citation_id=f"citation:{hit.chunk_id}",
            chunk_id=hit.chunk_id,
            document_id=hit.document_id,
            company=hit.company,
            filing_type=hit.filing_type,
            filing_date=hit.filing_date,
            fiscal_label=hit.fiscal_label,
            section_name=hit.section_name,
            locator=hit.locator,
            excerpt=hit.excerpt,
            score=hit.score,
        )

    def _is_citable(self, hit: RetrievalHit) -> bool:
        if not hit.metadata_complete:
            return False
        required_fields = (
            hit.chunk_id,
            hit.document_id,
            hit.company,
            hit.filing_type,
            hit.fiscal_label,
            hit.section_name,
            hit.locator,
            hit.excerpt,
        )
        return all(bool(field.strip()) for field in required_fields)


def _expect_attr(raw_hit: object, attribute_name: str) -> object:
    if not hasattr(raw_hit, attribute_name):
        raise TypeError(f"retrieval result is missing required attribute {attribute_name!r}.")
    return getattr(raw_hit, attribute_name)


def _expect_str_attr(raw_hit: object, attribute_name: str) -> str:
    value = _expect_attr(raw_hit, attribute_name)
    if not isinstance(value, str):
        raise TypeError(f"retrieval result {attribute_name!r} must be a string.")
    return value


def _read_str_attr(raw_hit: object, attribute_name: str) -> str:
    if not hasattr(raw_hit, attribute_name):
        return ""
    value = getattr(raw_hit, attribute_name)
    if not isinstance(value, str):
        raise TypeError(f"retrieval result {attribute_name!r} must be a string.")
    return value


def _expect_date_attr(raw_hit: object, attribute_name: str) -> date:
    value = _expect_attr(raw_hit, attribute_name)
    if not isinstance(value, date):
        raise TypeError(f"retrieval result {attribute_name!r} must be a date.")
    return value


def _split_locator(source_uri: object, *, fallback_locator: object) -> tuple[str, str]:
    if not isinstance(source_uri, str):
        raise TypeError("retrieval result source_uri must be a string.")
    normalized_source_uri = source_uri.strip()
    fallback = ""
    if isinstance(fallback_locator, str):
        fallback = fallback_locator.strip()

    if not normalized_source_uri:
        return "", fallback

    document_id, _, locator = normalized_source_uri.partition("#")
    normalized_document_id = document_id.strip()
    normalized_locator = locator.strip()

    if normalized_document_id:
        if normalized_locator:
            return normalized_document_id, normalized_locator
        return normalized_document_id, fallback

    if normalized_locator:
        return "", normalized_locator
    return "", fallback


def _iter_requested_filters(request: RetrievalRequest) -> Iterable[str]:
    if request.company_filters:
        yield "company"
    if request.filing_filters:
        yield "filing"
    if request.period_filters:
        yield "period"
    if request.section_filters:
        yield "section"
    if request.index_name is not None:
        yield "index"


__all__ = ["RetrievalService"]
