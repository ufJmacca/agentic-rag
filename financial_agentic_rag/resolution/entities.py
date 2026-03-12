from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from financial_agentic_rag.adapters.sql_fixture import CompanyResolution, FixtureSqlWarehouseAdapter


@dataclass(frozen=True, slots=True)
class CompanyResolutionResult:
    status: str
    reason: str
    companies: tuple[CompanyResolution, ...] = ()
    options: tuple[str, ...] = ()
    message: str | None = None


def resolve_companies(
    question: str,
    *,
    warehouse: FixtureSqlWarehouseAdapter,
    company_scope: Sequence[str] = (),
) -> CompanyResolutionResult:
    if company_scope:
        return _resolve_from_company_scope(company_scope, warehouse)

    matches_by_phrase = _find_matches_in_question(question, warehouse)
    if not matches_by_phrase:
        return CompanyResolutionResult(
            status="clarification_required",
            reason="company_resolution_missing",
            message="The request needs an explicit company or company_scope.",
        )

    ambiguous_options = tuple(
        sorted(
            {
                match.ticker
                for matches in matches_by_phrase.values()
                if len(matches) > 1
                for match in matches
            }
        )
    )
    if ambiguous_options:
        return CompanyResolutionResult(
            status="clarification_required",
            reason="company_resolution_ambiguous",
            options=ambiguous_options,
            message="The company reference matched more than one issuer.",
        )

    companies = _dedupe_companies(tuple(match[0] for match in matches_by_phrase.values()))
    return CompanyResolutionResult(
        status="ok",
        reason="company_question_match",
        companies=companies,
    )


def _resolve_from_company_scope(
    company_scope: Sequence[str],
    warehouse: FixtureSqlWarehouseAdapter,
) -> CompanyResolutionResult:
    resolved_companies: list[CompanyResolution] = []
    ambiguous_options: set[str] = set()
    missing_aliases: list[str] = []

    for alias in company_scope:
        matches = warehouse.resolve_company(alias)
        if not matches:
            missing_aliases.append(alias)
            continue
        if len(matches) > 1:
            ambiguous_options.update(match.ticker for match in matches)
            continue
        resolved_companies.append(matches[0])

    if ambiguous_options:
        return CompanyResolutionResult(
            status="clarification_required",
            reason="company_resolution_ambiguous",
            options=tuple(sorted(ambiguous_options)),
            message="company_scope contains an ambiguous alias.",
        )

    if missing_aliases:
        return CompanyResolutionResult(
            status="clarification_required",
            reason="company_resolution_missing",
            message="company_scope contains an unknown company alias.",
        )

    return CompanyResolutionResult(
        status="ok",
        reason="company_scope_explicit",
        companies=_dedupe_companies(resolved_companies),
    )


def _find_matches_in_question(
    question: str,
    warehouse: FixtureSqlWarehouseAdapter,
) -> dict[str, tuple[CompanyResolution, ...]]:
    normalized_question = f" {_normalize_phrase(question)} "
    phrases: dict[str, tuple[CompanyResolution, ...]] = {}

    for company in warehouse.catalog.companies:
        candidates = {
            company.company_name,
            company.ticker,
            *company.aliases,
        }
        for candidate in candidates:
            normalized_candidate = _normalize_phrase(candidate)
            if not normalized_candidate:
                continue
            if f" {normalized_candidate} " not in normalized_question:
                continue
            phrases.setdefault(candidate, warehouse.resolve_company(candidate))

    return phrases


def _dedupe_companies(companies: Sequence[CompanyResolution]) -> tuple[CompanyResolution, ...]:
    ordered: dict[str, CompanyResolution] = {}
    for company in companies:
        ordered.setdefault(company.company_id, company)
    return tuple(ordered.values())


def _normalize_phrase(value: str) -> str:
    lowered = value.lower()
    alphanumeric = re.sub(r"[^a-z0-9]+", " ", lowered)
    return " ".join(alphanumeric.split())


__all__ = ["CompanyResolutionResult", "resolve_companies"]
