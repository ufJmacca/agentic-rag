from __future__ import annotations

import re
from dataclasses import replace

from .models import RetrievalHit, RetrievalRequest


def filter_hits(
    hits: tuple[RetrievalHit, ...],
    request: RetrievalRequest,
) -> tuple[RetrievalHit, ...]:
    return tuple(hit for hit in hits if _matches_all_filters(hit, request))


def rerank_hits(
    hits: tuple[RetrievalHit, ...],
    request: RetrievalRequest,
) -> tuple[RetrievalHit, ...]:
    query_terms = _tokenize(request.query)
    reranked_hits = tuple(
        replace(hit, score=_score_hit(hit, request, query_terms))
        for hit in hits
    )
    return tuple(
        sorted(
            reranked_hits,
            key=lambda hit: (
                -hit.score,
                -hit.filing_date.toordinal(),
                hit.chunk_id,
            ),
        )
    )


def _score_hit(hit: RetrievalHit, request: RetrievalRequest, query_terms: set[str]) -> float:
    searchable_text = " ".join(
        (
            hit.company,
            hit.filing_type,
            hit.fiscal_label,
            hit.section_name,
            hit.excerpt,
        )
    )
    overlap = len(query_terms & _tokenize(searchable_text))
    score = hit.score + float(overlap)

    normalized_company = _normalize_text(hit.company)
    normalized_period = _normalize_text(hit.fiscal_label)
    normalized_filing_type = _normalize_text(hit.filing_type)
    normalized_section_name = _normalize_text(hit.section_name)

    if any(_normalize_text(value) == normalized_company for value in request.company_filters):
        score += 4.0
    if any(_normalize_text(value) == normalized_period for value in request.period_filters):
        score += 2.0
    if any(_normalize_text(value) == normalized_filing_type for value in request.filing_filters):
        score += 1.0
    if any(_normalize_text(value) == normalized_section_name for value in request.section_filters):
        score += 1.0

    return score


def _matches_all_filters(hit: RetrievalHit, request: RetrievalRequest) -> bool:
    return (
        _matches_filter_values(hit.filing_type, request.filing_filters)
        and _matches_filter_values(hit.section_name, request.section_filters)
    )


def _matches_filter_values(value: str, filters: tuple[str, ...]) -> bool:
    if not filters:
        return True
    normalized_value = _normalize_text(value)
    return any(_normalize_text(filter_value) == normalized_value for filter_value in filters)


def _normalize_text(value: str) -> str:
    return " ".join(value.lower().split())


def _tokenize(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.lower()))


__all__ = ["filter_hits", "rerank_hits"]
