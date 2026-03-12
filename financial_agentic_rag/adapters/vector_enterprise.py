from __future__ import annotations

import re
from dataclasses import dataclass

from financial_agentic_rag.config import AppSettings
from financial_agentic_rag.contracts import FILINGS_CONTRACT_ID

_VERTEX_INDEX_PATTERN = re.compile(
    r"^projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)/indexes/(?P<index>[^/]+)$"
)
_AVAILABLE_INDEXES = frozenset({"filings_v1"})


@dataclass(frozen=True, slots=True)
class VertexAIVectorSearchAdapter:
    project: str
    location: str
    index_name: str
    index_path: str
    contract_id: str = FILINGS_CONTRACT_ID

    @classmethod
    def from_settings(cls, settings: AppSettings) -> VertexAIVectorSearchAdapter:
        if settings.google_cloud_project is None:
            raise ValueError(
                "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_PROJECT is required when "
                "vector_backend='vertex_ai_vector_search'."
            )
        if settings.google_cloud_location is None:
            raise ValueError(
                "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_LOCATION is required when "
                "vector_backend='vertex_ai_vector_search'."
            )
        if settings.vector_index is None:
            raise ValueError(
                "FINANCIAL_AGENTIC_RAG_VECTOR_INDEX is required when "
                "vector_backend='vertex_ai_vector_search'."
            )

        match = _VERTEX_INDEX_PATTERN.fullmatch(settings.vector_index)
        if match is None:
            raise ValueError(
                "FINANCIAL_AGENTIC_RAG_VECTOR_INDEX must match "
                "projects/<project>/locations/<location>/indexes/<index>."
            )

        project = match.group("project")
        location = match.group("location")
        index_name = match.group("index")
        if index_name not in _AVAILABLE_INDEXES:
            raise LookupError(f"Vector index {index_name!r} is unavailable.")
        if project != settings.google_cloud_project or location != settings.google_cloud_location:
            raise ValueError(
                "FINANCIAL_AGENTIC_RAG_VECTOR_INDEX must match the configured "
                "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_PROJECT and "
                "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_LOCATION."
            )

        return cls(
            project=project,
            location=location,
            index_name=index_name,
            index_path=settings.vector_index,
        )

    def search(self, query: str, **_: object) -> tuple[object, ...]:
        raise RuntimeError(
            "Enterprise vector search is not available in the local enterprise "
            f"stub for {self.index_name!r}."
        )

    def search_with_filters(self, request: object) -> tuple[object, ...]:
        raise RuntimeError(
            "Enterprise vector search is not available in the local enterprise "
            f"stub for {self.index_name!r}."
        )


__all__ = ["VertexAIVectorSearchAdapter"]
