from __future__ import annotations

from dataclasses import dataclass
from datetime import date


def _ensure_non_empty(field_name: str, value: str) -> str:
    normalized_value = value.strip()
    if not normalized_value:
        raise ValueError(f"{field_name} must not be blank.")
    return normalized_value


def _ensure_optional_non_empty(field_name: str, value: str | None) -> str | None:
    if value is None:
        return None
    return _ensure_non_empty(field_name, value)


def _normalize_string(value: str) -> str:
    return value.strip()


def _normalize_filters(field_name: str, values: tuple[str, ...]) -> tuple[str, ...]:
    normalized_values = tuple(_ensure_non_empty(field_name, value) for value in values)
    return tuple(dict.fromkeys(normalized_values))


def _ensure_positive_int(field_name: str, value: int) -> int:
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")
    return value


def _ensure_float(field_name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be numeric.")
    return float(value)


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    query: str
    company_filters: tuple[str, ...] = ()
    filing_filters: tuple[str, ...] = ()
    period_filters: tuple[str, ...] = ()
    section_filters: tuple[str, ...] = ()
    top_k: int = 8
    index_name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "query", _ensure_non_empty("query", self.query))
        object.__setattr__(
            self,
            "company_filters",
            _normalize_filters("company_filters", self.company_filters),
        )
        object.__setattr__(
            self,
            "filing_filters",
            _normalize_filters("filing_filters", self.filing_filters),
        )
        object.__setattr__(
            self,
            "period_filters",
            _normalize_filters("period_filters", self.period_filters),
        )
        object.__setattr__(
            self,
            "section_filters",
            _normalize_filters("section_filters", self.section_filters),
        )
        object.__setattr__(self, "top_k", _ensure_positive_int("top_k", self.top_k))
        object.__setattr__(
            self,
            "index_name",
            _ensure_optional_non_empty("index_name", self.index_name),
        )


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    chunk_id: str
    document_id: str
    company: str
    filing_type: str
    filing_date: date
    fiscal_label: str
    section_name: str
    locator: str
    excerpt: str
    score: float
    metadata_complete: bool
    source_uri: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "chunk_id", _ensure_non_empty("chunk_id", self.chunk_id))
        object.__setattr__(
            self,
            "document_id",
            _normalize_string(self.document_id),
        )
        object.__setattr__(self, "company", _ensure_non_empty("company", self.company))
        object.__setattr__(
            self,
            "filing_type",
            _ensure_non_empty("filing_type", self.filing_type),
        )
        object.__setattr__(
            self,
            "fiscal_label",
            _ensure_non_empty("fiscal_label", self.fiscal_label),
        )
        object.__setattr__(
            self,
            "section_name",
            _normalize_string(self.section_name),
        )
        object.__setattr__(self, "locator", _normalize_string(self.locator))
        object.__setattr__(self, "excerpt", _normalize_string(self.excerpt))
        object.__setattr__(self, "score", _ensure_float("score", self.score))
        object.__setattr__(self, "source_uri", _normalize_string(self.source_uri))


@dataclass(frozen=True, slots=True)
class RetrievalCitation:
    citation_id: str
    chunk_id: str
    document_id: str
    company: str
    filing_type: str
    filing_date: date
    fiscal_label: str
    section_name: str
    locator: str
    excerpt: str
    score: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "citation_id",
            _ensure_non_empty("citation_id", self.citation_id),
        )
        object.__setattr__(self, "chunk_id", _ensure_non_empty("chunk_id", self.chunk_id))
        object.__setattr__(
            self,
            "document_id",
            _ensure_non_empty("document_id", self.document_id),
        )
        object.__setattr__(self, "company", _ensure_non_empty("company", self.company))
        object.__setattr__(
            self,
            "filing_type",
            _ensure_non_empty("filing_type", self.filing_type),
        )
        object.__setattr__(
            self,
            "fiscal_label",
            _ensure_non_empty("fiscal_label", self.fiscal_label),
        )
        object.__setattr__(
            self,
            "section_name",
            _ensure_non_empty("section_name", self.section_name),
        )
        object.__setattr__(self, "locator", _ensure_non_empty("locator", self.locator))
        object.__setattr__(self, "excerpt", _ensure_non_empty("excerpt", self.excerpt))
        object.__setattr__(self, "score", _ensure_float("score", self.score))


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    request: RetrievalRequest
    hits: tuple[RetrievalHit, ...]
    citations: tuple[RetrievalCitation, ...]
    dropped_chunk_ids: tuple[str, ...] = ()
    server_side_filters_applied: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "dropped_chunk_ids",
            _normalize_filters("dropped_chunk_ids", self.dropped_chunk_ids),
        )


__all__ = [
    "RetrievalCitation",
    "RetrievalHit",
    "RetrievalRequest",
    "RetrievalResult",
]
