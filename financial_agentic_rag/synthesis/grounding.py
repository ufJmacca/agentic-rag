from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable

from financial_agentic_rag.retrieval.models import RetrievalCitation
from financial_agentic_rag.sql.executor import SqlExecutionResult


def _ensure_non_empty(field_name: str, value: str) -> str:
    normalized_value = value.strip()
    if not normalized_value:
        raise ValueError(f"{field_name} must not be blank.")
    return normalized_value


def build_sql_cell_ref(result_id: str, row_id: str, column_name: str) -> str:
    normalized_result_id = _ensure_non_empty("result_id", result_id)
    normalized_row_id = _ensure_non_empty("row_id", row_id)
    normalized_column_name = _ensure_non_empty("column_name", column_name)
    return f"sql:{normalized_result_id}:{normalized_row_id}:{normalized_column_name}"


def collect_sql_cell_refs(sql_result: SqlExecutionResult | None) -> tuple[str, ...]:
    if sql_result is None:
        return ()
    return tuple(
        build_sql_cell_ref(sql_result.result_id, row.row_id, column_name)
        for row in sql_result.rows
        for column_name in sql_result.columns
    )


def collect_citation_ids(citations: Iterable[RetrievalCitation]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(citation.citation_id for citation in citations))


def normalize_grounding_refs(
    *,
    citation_ids: Iterable[str],
    sql_cell_refs: Iterable[str],
    valid_citation_ids: frozenset[str],
    valid_sql_cell_refs: frozenset[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    normalized_citation_ids = tuple(
        dict.fromkeys(
            citation_id
            for citation_id in citation_ids
            if citation_id in valid_citation_ids
        )
    )
    normalized_sql_cell_refs = tuple(
        dict.fromkeys(
            sql_cell_ref
            for sql_cell_ref in sql_cell_refs
            if sql_cell_ref in valid_sql_cell_refs
        )
    )
    return normalized_citation_ids, normalized_sql_cell_refs


def build_claim_id(
    *,
    section: str,
    kind: str,
    text: str,
    inference: bool,
    citation_ids: Iterable[str],
    sql_cell_refs: Iterable[str],
) -> str:
    fingerprint = json.dumps(
        {
            "section": _ensure_non_empty("section", section),
            "kind": _ensure_non_empty("kind", kind),
            "text": _ensure_non_empty("text", text),
            "inference": inference,
            "citation_ids": tuple(citation_ids),
            "sql_cell_refs": tuple(sql_cell_refs),
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:12]
    return f"claim:{section}:{digest}"


__all__ = [
    "build_claim_id",
    "build_sql_cell_ref",
    "collect_citation_ids",
    "collect_sql_cell_refs",
    "normalize_grounding_refs",
]
