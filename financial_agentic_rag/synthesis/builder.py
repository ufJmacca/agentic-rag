from __future__ import annotations

from dataclasses import dataclass

from financial_agentic_rag.a2ui.builder import build_a2ui_payload
from financial_agentic_rag.retrieval.models import RetrievalCitation
from financial_agentic_rag.sql.executor import SqlExecutionResult

from .grounding import (
    build_sql_cell_ref,
    build_claim_id,
    collect_citation_ids,
    collect_sql_cell_refs,
    normalize_grounding_refs,
)

SECTION_TITLES = {
    "direct_answer": "Direct answer",
    "reported_facts": "Reported facts",
    "calculated_metrics": "Calculated metrics",
    "interpretation": "Interpretation",
    "mismatch": "Mismatch",
    "limitations": "Limitations",
}
SECTION_ORDER = tuple(SECTION_TITLES)
CLAIM_KINDS = frozenset(
    {
        "direct_answer",
        "reported_fact",
        "calculated_metric",
        "interpretation",
        "mismatch",
        "limitation",
    }
)
POSITIVE_DIRECTION_TERMS = (
    "increase",
    "increased",
    "expanded",
    "expansion",
    "grew",
    "growth",
    "improved",
    "higher",
    "stronger",
)
NEGATIVE_DIRECTION_TERMS = (
    "decrease",
    "decreased",
    "decline",
    "declined",
    "contracted",
    "contraction",
    "lower",
    "weaker",
    "pressure",
)


def _ensure_non_empty(field_name: str, value: str) -> str:
    normalized_value = value.strip()
    if not normalized_value:
        raise ValueError(f"{field_name} must not be blank.")
    return normalized_value


def _normalize_refs(values: tuple[str, ...]) -> tuple[str, ...]:
    normalized_values = tuple(_ensure_non_empty("grounding_ref", value) for value in values)
    return tuple(dict.fromkeys(normalized_values))


@dataclass(frozen=True, slots=True)
class ClaimDraft:
    section: str
    kind: str
    text: str
    inference: bool = False
    citation_ids: tuple[str, ...] = ()
    sql_cell_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        normalized_section = _ensure_non_empty("section", self.section)
        if normalized_section not in SECTION_TITLES:
            allowed_sections = ", ".join(SECTION_ORDER)
            raise ValueError(
                f"section must be one of {allowed_sections}; got {self.section!r}."
            )
        normalized_kind = _ensure_non_empty("kind", self.kind)
        if normalized_kind not in CLAIM_KINDS:
            allowed_kinds = ", ".join(sorted(CLAIM_KINDS))
            raise ValueError(f"kind must be one of {allowed_kinds}; got {self.kind!r}.")

        object.__setattr__(self, "section", normalized_section)
        object.__setattr__(self, "kind", normalized_kind)
        object.__setattr__(self, "text", _ensure_non_empty("text", self.text))
        object.__setattr__(self, "citation_ids", _normalize_refs(self.citation_ids))
        object.__setattr__(self, "sql_cell_refs", _normalize_refs(self.sql_cell_refs))


def build_grounded_response(
    *,
    route: str,
    claim_drafts: tuple[ClaimDraft, ...] = (),
    sql_result: SqlExecutionResult | None = None,
    citations: tuple[RetrievalCitation, ...] = (),
) -> dict[str, object]:
    citation_lookup = {citation.citation_id: citation for citation in citations}
    valid_citation_ids = frozenset(collect_citation_ids(citations))
    valid_sql_cell_refs = frozenset(collect_sql_cell_refs(sql_result))
    fallback_grounding = _build_fallback_grounding(
        valid_citation_ids=valid_citation_ids,
        valid_sql_cell_refs=valid_sql_cell_refs,
    )

    sections: dict[str, list[dict[str, object]]] = {section: [] for section in SECTION_ORDER}
    emitted_mismatch_signatures: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    status = "ok"
    for draft in claim_drafts:
        citation_ids, sql_cell_refs = normalize_grounding_refs(
            citation_ids=draft.citation_ids,
            sql_cell_refs=draft.sql_cell_refs,
            valid_citation_ids=valid_citation_ids,
            valid_sql_cell_refs=valid_sql_cell_refs,
        )

        requires_dual_grounding = route == "hybrid" and draft.kind in {
            "interpretation",
            "mismatch",
        }
        if requires_dual_grounding and (
            not citation_ids or not sql_cell_refs
        ):
            status = "partial"
            _append_limitation(
                sections=sections,
                text=_dual_grounding_limitation_text(draft.kind),
                citation_ids=citation_ids,
                sql_cell_refs=sql_cell_refs,
                fallback_grounding=fallback_grounding,
            )
            continue

        grounding_signature = (citation_ids, sql_cell_refs)
        if draft.kind == "mismatch":
            emitted_mismatch_signatures.add(grounding_signature)

        mismatch_text = _detect_conflicting_interpretation(
            route=route,
            draft=draft,
            citation_ids=citation_ids,
            sql_cell_refs=sql_cell_refs,
            citations_by_id=citation_lookup,
            sql_result=sql_result,
        )
        if mismatch_text is not None:
            if grounding_signature not in emitted_mismatch_signatures:
                emitted_mismatch_signatures.add(grounding_signature)
                sections["mismatch"].append(
                    _build_claim_payload(
                        section="mismatch",
                        kind="mismatch",
                        text=mismatch_text,
                        inference=True,
                        citation_ids=citation_ids,
                        sql_cell_refs=sql_cell_refs,
                    )
                )
            continue

        if not citation_ids and not sql_cell_refs:
            status = "partial"
            _append_limitation(
                sections=sections,
                text=f"An ungrounded {draft.kind} claim was omitted.",
                citation_ids=(),
                sql_cell_refs=(),
                fallback_grounding=fallback_grounding,
            )
            continue

        sections[draft.section].append(
            _build_claim_payload(
                section=draft.section,
                kind=draft.kind,
                text=draft.text,
                inference=draft.inference,
                citation_ids=citation_ids,
                sql_cell_refs=sql_cell_refs,
            )
        )

    ordered_sections = [
        {
            "section_id": section_id,
            "title": SECTION_TITLES[section_id],
            "claims": claims,
        }
        for section_id in SECTION_ORDER
        if (claims := sections[section_id])
    ]
    return {
        "status": status,
        "route": _ensure_non_empty("route", route),
        "answer_sections": ordered_sections,
        "a2ui": build_a2ui_payload(sql_result),
    }


def _build_fallback_grounding(
    *,
    valid_citation_ids: frozenset[str],
    valid_sql_cell_refs: frozenset[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    fallback_citation_ids = (sorted(valid_citation_ids)[0],) if valid_citation_ids else ()
    fallback_sql_cell_refs = ()
    if valid_sql_cell_refs:
        preferred_sql_cell_refs = sorted(
            sql_cell_ref for sql_cell_ref in valid_sql_cell_refs if sql_cell_ref.endswith(":value")
        )
        if preferred_sql_cell_refs:
            fallback_sql_cell_refs = (preferred_sql_cell_refs[0],)
        else:
            fallback_sql_cell_refs = (sorted(valid_sql_cell_refs)[0],)
    return fallback_citation_ids, fallback_sql_cell_refs


def _append_limitation(
    *,
    sections: dict[str, list[dict[str, object]]],
    text: str,
    citation_ids: tuple[str, ...],
    sql_cell_refs: tuple[str, ...],
    fallback_grounding: tuple[tuple[str, ...], tuple[str, ...]],
) -> None:
    if citation_ids or sql_cell_refs:
        limitation_citation_ids = citation_ids
        limitation_sql_cell_refs = sql_cell_refs
    else:
        limitation_citation_ids = fallback_grounding[0]
        limitation_sql_cell_refs = fallback_grounding[1]
    if not limitation_citation_ids and not limitation_sql_cell_refs:
        return
    sections["limitations"].append(
        _build_claim_payload(
            section="limitations",
            kind="limitation",
            text=text,
            inference=False,
            citation_ids=limitation_citation_ids,
            sql_cell_refs=limitation_sql_cell_refs,
        )
    )


def _dual_grounding_limitation_text(kind: str) -> str:
    if kind == "interpretation":
        return (
            "Interpretation was withheld because the claim did not include both "
            "retrieval citations and SQL cell refs."
        )
    return (
        f"{_humanize_kind(kind)} was withheld because the claim did not include both "
        "retrieval citations and SQL cell refs."
    )


def _humanize_kind(kind: str) -> str:
    return kind.replace("_", " ").capitalize()


def _detect_conflicting_interpretation(
    *,
    route: str,
    draft: ClaimDraft,
    citation_ids: tuple[str, ...],
    sql_cell_refs: tuple[str, ...],
    citations_by_id: dict[str, RetrievalCitation],
    sql_result: SqlExecutionResult | None,
) -> str | None:
    if route != "hybrid" or draft.kind != "interpretation":
        return None
    narrative_direction = _direction_from_narrative(
        draft=draft,
        citation_ids=citation_ids,
        citations_by_id=citations_by_id,
    )
    sql_direction = _direction_from_sql(sql_result=sql_result, sql_cell_refs=sql_cell_refs)
    if narrative_direction is None or sql_direction is None or narrative_direction == sql_direction:
        return None
    metric_label = _metric_label(sql_result=sql_result, sql_cell_refs=sql_cell_refs)
    narrative_phrase = _narrative_phrase(metric_label=metric_label, direction=narrative_direction)
    sql_phrase = "increased" if sql_direction == "positive" else "declined"
    return (
        f"Management described {narrative_phrase}, but the SQL-backed "
        f"{metric_label} {sql_phrase} over the same period."
    )


def _direction_from_narrative(
    *,
    draft: ClaimDraft,
    citation_ids: tuple[str, ...],
    citations_by_id: dict[str, RetrievalCitation],
) -> str | None:
    narrative_text = " ".join(
        part
        for part in (
            draft.text,
            *(citations_by_id[citation_id].excerpt for citation_id in citation_ids),
        )
        if part
    ).lower()
    positive_hits = sum(term in narrative_text for term in POSITIVE_DIRECTION_TERMS)
    negative_hits = sum(term in narrative_text for term in NEGATIVE_DIRECTION_TERMS)
    if positive_hits == negative_hits:
        return None
    return "positive" if positive_hits > negative_hits else "negative"


def _direction_from_sql(
    *,
    sql_result: SqlExecutionResult | None,
    sql_cell_refs: tuple[str, ...],
) -> str | None:
    if sql_result is None:
        return None
    referenced_values = _sql_values_for_refs(sql_result=sql_result, sql_cell_refs=sql_cell_refs)
    if len(referenced_values) < 2:
        return None
    first_value = referenced_values[0]
    last_value = referenced_values[-1]
    if last_value > first_value:
        return "positive"
    if last_value < first_value:
        return "negative"
    return None


def _sql_values_for_refs(
    *,
    sql_result: SqlExecutionResult,
    sql_cell_refs: tuple[str, ...],
) -> tuple[float, ...]:
    referenced_ref_set = frozenset(sql_cell_refs)
    values: list[float] = []
    for row in sql_result.rows:
        sql_cell_ref = build_sql_cell_ref(sql_result.result_id, row.row_id, "value")
        if sql_cell_ref not in referenced_ref_set:
            continue
        value = row.values.get("value")
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        values.append(float(value))
    return tuple(values)


def _metric_label(
    *,
    sql_result: SqlExecutionResult | None,
    sql_cell_refs: tuple[str, ...],
) -> str:
    if sql_result is None:
        return "metric"
    referenced_row_ids = {
        sql_cell_ref.split(":")[2]
        for sql_cell_ref in sql_cell_refs
        if sql_cell_ref.count(":") >= 3
    }
    for row in sql_result.rows:
        if row.row_id not in referenced_row_ids:
            continue
        metric_name = row.values.get("metric_name")
        if isinstance(metric_name, str) and metric_name.strip():
            normalized_metric = metric_name.removesuffix("_pct")
            return normalized_metric.replace("_", " ")
    return "metric"


def _narrative_phrase(*, metric_label: str, direction: str) -> str:
    if "margin" in metric_label and direction == "positive":
        return "margin expansion"
    if "margin" in metric_label and direction == "negative":
        return "margin pressure"
    if direction == "positive":
        return f"{metric_label} improvement"
    return f"{metric_label} deterioration"


def _build_claim_payload(
    *,
    section: str,
    kind: str,
    text: str,
    inference: bool,
    citation_ids: tuple[str, ...],
    sql_cell_refs: tuple[str, ...],
) -> dict[str, object]:
    return {
        "claim_id": build_claim_id(
            section=section,
            kind=kind,
            text=text,
            inference=inference,
            citation_ids=citation_ids,
            sql_cell_refs=sql_cell_refs,
        ),
        "claim_kind": kind,
        "text": text,
        "inference": inference,
        "grounding_refs": {
            "citation_ids": list(citation_ids),
            "sql_cell_refs": list(sql_cell_refs),
        },
    }


__all__ = ["ClaimDraft", "build_grounded_response"]
