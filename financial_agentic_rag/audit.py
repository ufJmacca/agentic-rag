from __future__ import annotations

import hashlib
from collections.abc import Sequence

from financial_agentic_rag.retrieval.models import RetrievalCitation
from financial_agentic_rag.sql.executor import SqlExecutionResult


def build_audit_payload(
    *,
    question: str,
    route: str,
    route_reason: str,
    companies: Sequence[object],
    period_labels: Sequence[str],
    metric_definition: dict[str, object],
    citations: Sequence[RetrievalCitation],
    retrieved_chunk_ids: Sequence[str],
    sql_result: SqlExecutionResult | None,
    answer_sections: Sequence[dict[str, object]],
    degradation_flags: dict[str, bool],
    timings_ms: dict[str, float],
    session: dict[str, object],
    debug_enabled: bool,
) -> dict[str, object]:
    result_ids = [sql_result.result_id] if sql_result is not None else []
    audit_payload: dict[str, object] = {
        "route_reason": route_reason,
        "resolved_entities": {
            "companies": [
                {
                    "company_id": getattr(company, "company_id", ""),
                    "company_name": getattr(company, "company_name", ""),
                    "ticker": getattr(company, "ticker", ""),
                }
                for company in companies
            ],
            "period_labels": list(period_labels),
        },
        "selected_metric_definition": dict(metric_definition),
        "retrieved_chunk_ids": list(dict.fromkeys(retrieved_chunk_ids)),
        "result_ids": result_ids,
        "grounding_index": _build_grounding_index(answer_sections, sql_result=sql_result),
        "degradation_flags": dict(degradation_flags),
        "timings_ms": dict(timings_ms),
        "query_hash": _resolve_query_hash(question=question, route=route, sql_result=sql_result),
        "session": dict(session),
        "debug_enabled": debug_enabled,
    }
    if debug_enabled and sql_result is not None:
        audit_payload["sql_text"] = sql_result.sql
    if citations:
        audit_payload["citation_count"] = len(citations)
    return audit_payload


def serialize_citations(citations: Sequence[RetrievalCitation]) -> list[dict[str, object]]:
    return [
        {
            "citation_id": citation.citation_id,
            "chunk_id": citation.chunk_id,
            "document_id": citation.document_id,
            "company": citation.company,
            "filing_type": citation.filing_type,
            "filing_date": citation.filing_date.isoformat(),
            "fiscal_label": citation.fiscal_label,
            "section_name": citation.section_name,
            "locator": citation.locator,
            "excerpt": citation.excerpt,
            "score": citation.score,
        }
        for citation in citations
    ]


def _build_grounding_index(
    answer_sections: Sequence[dict[str, object]],
    *,
    sql_result: SqlExecutionResult | None,
) -> dict[str, list[str]]:
    citation_ids: list[str] = []
    sql_cell_refs: list[str] = []
    for section in answer_sections:
        claims = section.get("claims", [])
        if not isinstance(claims, list):
            continue
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            grounding_refs = claim.get("grounding_refs", {})
            if not isinstance(grounding_refs, dict):
                continue
            for citation_id in grounding_refs.get("citation_ids", []):
                if isinstance(citation_id, str) and citation_id not in citation_ids:
                    citation_ids.append(citation_id)
            for sql_cell_ref in grounding_refs.get("sql_cell_refs", []):
                if isinstance(sql_cell_ref, str) and sql_cell_ref not in sql_cell_refs:
                    sql_cell_refs.append(sql_cell_ref)
    sql_result_ids = [sql_result.result_id] if sql_result is not None else []
    return {
        "citation_ids": citation_ids,
        "sql_result_ids": sql_result_ids,
        "sql_cell_refs": sql_cell_refs,
    }


def _resolve_query_hash(
    *,
    question: str,
    route: str,
    sql_result: SqlExecutionResult | None,
) -> str:
    if sql_result is not None:
        return sql_result.query_hash
    hash_basis = f"NO_SQL::{route}::{question}"
    return hashlib.sha256(hash_basis.encode("utf-8")).hexdigest()


__all__ = ["build_audit_payload", "serialize_citations"]
