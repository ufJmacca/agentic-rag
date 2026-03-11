from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from financial_agentic_rag.contracts import FINANCE_CONTRACT_ID
from financial_agentic_rag.models import NumericValue

DEFAULT_SQL_FIXTURE_PATH = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "sql" / "catalog.json"
)


@dataclass(frozen=True, slots=True)
class CompanyResolution:
    company_id: str
    company_name: str
    ticker: str
    aliases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FiscalPeriod:
    company_id: str
    label: str
    fiscal_year: int
    fiscal_quarter: str
    period_end: date


@dataclass(frozen=True, slots=True)
class FinanceFactRow:
    company_id: str
    company_name: str
    ticker: str
    fiscal_period: str
    statement_basis: str
    metric_name: str
    value: NumericValue
    unit: str
    scale: str
    is_derived: bool
    segment_name: str | None = None


@dataclass(frozen=True, slots=True)
class SqlFixtureQuery:
    query_id: str
    sql: str
    columns: tuple[str, ...]
    metric_name: str
    statement_basis: str
    units: dict[str, str]
    rows: tuple[FinanceFactRow, ...]


@dataclass(frozen=True, slots=True)
class SqlFixtureResult:
    query_id: str
    sql: str
    columns: tuple[str, ...]
    metric_name: str
    statement_basis: str
    units: dict[str, str]
    rows: tuple[FinanceFactRow, ...]
    contract_id: str = FINANCE_CONTRACT_ID


@dataclass(frozen=True, slots=True)
class SqlFixtureCatalog:
    companies: tuple[CompanyResolution, ...]
    fiscal_periods: tuple[FiscalPeriod, ...]
    queries: tuple[SqlFixtureQuery, ...]


class FixtureSqlWarehouseAdapter:
    """Deterministic finance warehouse fixture for local and CI runs."""

    def __init__(self, fixture_path: Path | None = None) -> None:
        self.fixture_path = fixture_path or DEFAULT_SQL_FIXTURE_PATH
        self.catalog = load_sql_fixture_catalog(self.fixture_path)
        self.contract_id = FINANCE_CONTRACT_ID
        self._queries_by_id = {query.query_id: query for query in self.catalog.queries}
        self._queries_by_sql = {
            _normalize_sql(query.sql): query for query in self.catalog.queries
        }

    def resolve_company(self, alias: str) -> tuple[CompanyResolution, ...]:
        normalized_alias = _normalize_text(alias)
        matches = tuple(
            company
            for company in self.catalog.companies
            if normalized_alias == _normalize_text(company.company_name)
            or normalized_alias == _normalize_text(company.ticker)
            or normalized_alias in {_normalize_text(item) for item in company.aliases}
        )
        return tuple(sorted(matches, key=lambda company: company.ticker))

    def list_fiscal_periods(self, company_id: str) -> tuple[FiscalPeriod, ...]:
        matching_periods = (
            period for period in self.catalog.fiscal_periods if period.company_id == company_id
        )
        return tuple(sorted(matching_periods, key=lambda period: period.period_end, reverse=True))

    def execute(self, statement: str) -> SqlFixtureResult:
        query = self._queries_by_id.get(statement)
        if query is None:
            query = self._queries_by_sql.get(_normalize_sql(statement))

        if query is None:
            raise KeyError(f"Unknown fixture SQL statement: {statement!r}")

        return SqlFixtureResult(
            query_id=query.query_id,
            sql=query.sql,
            columns=query.columns,
            metric_name=query.metric_name,
            statement_basis=query.statement_basis,
            units=dict(query.units),
            rows=query.rows,
        )


def load_sql_fixture_catalog(path: Path) -> SqlFixtureCatalog:
    raw_catalog = json.loads(path.read_text(encoding="utf-8"))
    catalog = _expect_mapping(raw_catalog, "sql fixture catalog")

    companies = tuple(
        _parse_company(item)
        for item in _expect_list(catalog.get("companies"), "sql fixture companies")
    )
    fiscal_periods = tuple(
        _parse_fiscal_period(item)
        for item in _expect_list(catalog.get("fiscal_periods"), "sql fixture fiscal_periods")
    )
    queries = tuple(
        _parse_query(item)
        for item in _expect_list(catalog.get("queries"), "sql fixture queries")
    )

    return SqlFixtureCatalog(
        companies=companies,
        fiscal_periods=fiscal_periods,
        queries=queries,
    )


def _parse_company(value: object) -> CompanyResolution:
    company = _expect_mapping(value, "company")
    aliases = tuple(
        _expect_str(item, "company alias")
        for item in _expect_list(company.get("aliases"), "company aliases")
    )
    return CompanyResolution(
        company_id=_expect_str(company.get("company_id"), "company_id"),
        company_name=_expect_str(company.get("company_name"), "company_name"),
        ticker=_expect_str(company.get("ticker"), "ticker"),
        aliases=aliases,
    )


def _parse_fiscal_period(value: object) -> FiscalPeriod:
    period = _expect_mapping(value, "fiscal period")
    return FiscalPeriod(
        company_id=_expect_str(period.get("company_id"), "period company_id"),
        label=_expect_str(period.get("label"), "period label"),
        fiscal_year=_expect_int(period.get("fiscal_year"), "period fiscal_year"),
        fiscal_quarter=_expect_str(period.get("fiscal_quarter"), "period fiscal_quarter"),
        period_end=date.fromisoformat(_expect_str(period.get("period_end"), "period_end")),
    )


def _parse_query(value: object) -> SqlFixtureQuery:
    query = _expect_mapping(value, "query")
    rows = tuple(
        _parse_fact_row(item) for item in _expect_list(query.get("rows"), "query rows")
    )
    units = _expect_str_mapping(query.get("units"), "query units")
    columns = tuple(
        _expect_str(item, "query column")
        for item in _expect_list(query.get("columns"), "query columns")
    )
    return SqlFixtureQuery(
        query_id=_expect_str(query.get("query_id"), "query_id"),
        sql=_expect_str(query.get("sql"), "query sql"),
        columns=columns,
        metric_name=_expect_str(query.get("metric_name"), "metric_name"),
        statement_basis=_expect_str(query.get("statement_basis"), "statement_basis"),
        units=units,
        rows=rows,
    )


def _parse_fact_row(value: object) -> FinanceFactRow:
    row = _expect_mapping(value, "query row")
    segment_name_value = row.get("segment_name")
    segment_name = None if segment_name_value is None else _expect_str(
        segment_name_value,
        "segment_name",
    )
    return FinanceFactRow(
        company_id=_expect_str(row.get("company_id"), "row company_id"),
        company_name=_expect_str(row.get("company_name"), "row company_name"),
        ticker=_expect_str(row.get("ticker"), "row ticker"),
        fiscal_period=_expect_str(row.get("fiscal_period"), "row fiscal_period"),
        statement_basis=_expect_str(row.get("statement_basis"), "row statement_basis"),
        metric_name=_expect_str(row.get("metric_name"), "row metric_name"),
        value=_expect_number(row.get("value"), "row value"),
        unit=_expect_str(row.get("unit"), "row unit"),
        scale=_expect_str(row.get("scale"), "row scale"),
        is_derived=_expect_bool(row.get("is_derived"), "row is_derived"),
        segment_name=segment_name,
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


def _expect_int(value: object, context: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{context} must be an integer.")
    return value


def _expect_number(value: object, context: str) -> NumericValue:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be numeric.")
    return value


def _expect_str_mapping(value: object, context: str) -> dict[str, str]:
    mapping = _expect_mapping(value, context)
    return {key: _expect_str(item, f"{context}[{key}]") for key, item in mapping.items()}


def _normalize_sql(statement: str) -> str:
    return " ".join(statement.split()).strip().lower()


def _normalize_text(value: str) -> str:
    return " ".join(value.lower().split())


__all__ = [
    "CompanyResolution",
    "FinanceFactRow",
    "FiscalPeriod",
    "FixtureSqlWarehouseAdapter",
    "SqlFixtureCatalog",
    "SqlFixtureQuery",
    "SqlFixtureResult",
]
