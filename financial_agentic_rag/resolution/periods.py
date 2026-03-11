from __future__ import annotations

import re
from dataclasses import dataclass

from financial_agentic_rag.adapters.sql_fixture import (
    CompanyResolution,
    FiscalPeriod,
    FixtureSqlWarehouseAdapter,
)


@dataclass(frozen=True, slots=True)
class PeriodResolutionResult:
    status: str
    reason: str
    period_labels: tuple[str, ...] = ()
    message: str | None = None


def resolve_periods(
    question: str,
    *,
    companies: tuple[CompanyResolution, ...],
    warehouse: FixtureSqlWarehouseAdapter,
) -> PeriodResolutionResult:
    relative_period = _parse_relative_period(question)
    if relative_period is None:
        return PeriodResolutionResult(status="ok", reason="period_not_requested")

    if len(companies) != 1:
        return PeriodResolutionResult(
            status="clarification_required",
            reason="period_requires_comparable_basis",
            message="Relative periods across multiple companies require a comparable basis.",
        )

    company = companies[0]
    fiscal_period_dim = warehouse.list_fiscal_periods(company.company_id)
    if relative_period.unit == "quarters":
        period_labels = tuple(period.label for period in fiscal_period_dim[: relative_period.count])
    else:
        period_labels = _resolve_fiscal_years(
            fiscal_period_dim=fiscal_period_dim,
            year_count=relative_period.count,
        )

    if len(period_labels) != relative_period.count:
        return PeriodResolutionResult(
            status="clarification_required",
            reason="period_history_insufficient",
            message=(
                "Requested "
                f"{relative_period.count} {_format_relative_unit(relative_period)} for "
                f"{company.ticker}, but only {len(period_labels)} "
                f"{_format_relative_unit(relative_period, count=len(period_labels))} "
                "are available in fiscal_period_dim."
            ),
        )

    return PeriodResolutionResult(
        status="ok",
        reason="single_company_relative_period",
        period_labels=period_labels,
    )


@dataclass(frozen=True, slots=True)
class _RelativePeriod:
    count: int
    unit: str


def _parse_relative_period(question: str) -> _RelativePeriod | None:
    normalized_question = " ".join(question.lower().split())

    quarter_match = re.search(r"\blast\s+([a-z0-9]+)\s+quarters?\b", normalized_question)
    if quarter_match is not None:
        count = _parse_count_token(quarter_match.group(1))
        if count is not None:
            return _RelativePeriod(count=count, unit="quarters")

    year_match = re.search(r"\blast\s+([a-z0-9]+)\s+(?:fiscal\s+)?years?\b", normalized_question)
    if year_match is not None:
        count = _parse_count_token(year_match.group(1))
        if count is not None:
            return _RelativePeriod(count=count, unit="fiscal_years")

    if re.search(r"\blast year\b", normalized_question) is not None:
        return _RelativePeriod(count=1, unit="fiscal_years")

    if re.search(r"\blast quarter\b", normalized_question) is not None:
        return _RelativePeriod(count=1, unit="quarters")

    return None


def _resolve_fiscal_years(
    *,
    fiscal_period_dim: tuple[FiscalPeriod, ...],
    year_count: int,
) -> tuple[str, ...]:
    fiscal_years: list[int] = []
    for period in fiscal_period_dim:
        year = period.fiscal_year
        if year not in fiscal_years:
            fiscal_years.append(year)
        if len(fiscal_years) == year_count:
            break
    return tuple(f"FY{year}" for year in fiscal_years)


_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _parse_count_token(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token)


def _format_relative_unit(relative_period: _RelativePeriod, *, count: int | None = None) -> str:
    normalized_count = relative_period.count if count is None else count
    if relative_period.unit == "quarters":
        return "quarter" if normalized_count == 1 else "quarters"
    return "fiscal year" if normalized_count == 1 else "fiscal years"


__all__ = ["PeriodResolutionResult", "resolve_periods"]
