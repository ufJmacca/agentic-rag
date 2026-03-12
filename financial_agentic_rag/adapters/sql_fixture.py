from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from sqlglot import exp, parse
from sqlglot.errors import ParseError

from financial_agentic_rag.contracts import FINANCE_CONTRACT_ID
from financial_agentic_rag.metrics.registry import (
    ReportedMetricDefinition,
    resolve_metric,
)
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

        if query is not None:
            return SqlFixtureResult(
                query_id=query.query_id,
                sql=query.sql,
                columns=query.columns,
                metric_name=query.metric_name,
                statement_basis=query.statement_basis,
                units=dict(query.units),
                rows=query.rows,
            )

        return _execute_generated_sql(
            statement,
            fact_rows=self._all_fact_rows(),
        )

    def _all_fact_rows(self) -> tuple[FinanceFactRow, ...]:
        deduped_rows: dict[tuple[object, ...], FinanceFactRow] = {}
        for query in self.catalog.queries:
            for row in query.rows:
                row_key = (
                    row.company_id,
                    row.company_name,
                    row.ticker,
                    row.fiscal_period,
                    row.statement_basis,
                    row.metric_name,
                    row.value,
                    row.unit,
                    row.scale,
                    row.is_derived,
                    row.segment_name,
                )
                deduped_rows.setdefault(row_key, row)
        return tuple(deduped_rows.values())


def _execute_generated_sql(
    statement: str,
    *,
    fact_rows: tuple[FinanceFactRow, ...],
) -> SqlFixtureResult:
    parsed_statement = _parse_select_statement(statement)
    columns = _selected_columns(parsed_statement)

    if parsed_statement.args.get("with") is None:
        rows, metric_name, statement_basis = _materialize_reported_rows(
            parsed_statement,
            fact_rows=fact_rows,
        )
    else:
        rows, metric_name, statement_basis = _materialize_rollup_rows(
            parsed_statement,
            fact_rows=fact_rows,
        )

    metric_definition = resolve_metric(metric_name)
    value_unit = rows[0].unit if rows else metric_definition.unit
    query_hash = hashlib.sha256(_normalize_sql(statement).encode("utf-8")).hexdigest()
    return SqlFixtureResult(
        query_id=f"generated_{query_hash[:12]}",
        sql=statement,
        columns=columns,
        metric_name=metric_name,
        statement_basis=statement_basis,
        units={"value": value_unit},
        rows=rows,
    )


def _parse_select_statement(statement: str) -> exp.Select:
    try:
        parsed_statements = parse(statement)
    except ParseError as exc:
        raise KeyError(f"Unknown fixture SQL statement: {statement!r}") from exc

    if len(parsed_statements) != 1 or not isinstance(parsed_statements[0], exp.Select):
        raise KeyError(f"Unknown fixture SQL statement: {statement!r}")

    return parsed_statements[0]


def _selected_columns(statement: exp.Select) -> tuple[str, ...]:
    return tuple(
        projection.alias_or_name
        for projection in statement.expressions
        if projection.alias_or_name
    )


def _materialize_reported_rows(
    statement: exp.Select,
    *,
    fact_rows: tuple[FinanceFactRow, ...],
) -> tuple[tuple[FinanceFactRow, ...], str, str]:
    metric_names = _extract_filter_values(statement, "metric_name")
    company_ids = _extract_filter_values(statement, "company_id")
    period_labels = _extract_filter_values(statement, "fiscal_period")
    require_segment = _requires_non_null(statement, "segment_name")
    scoped_rows = tuple(
        row
        for row in fact_rows
        if _row_matches_filters(
            row,
            metric_names=metric_names,
            company_ids=company_ids,
            period_labels=period_labels,
            require_segment=require_segment,
        )
    )
    ordered_rows = _sort_rows(scoped_rows, statement)
    limit = _extract_limit(statement)
    if limit is not None:
        ordered_rows = ordered_rows[:limit]

    metric_name = metric_names[0]
    if ordered_rows:
        statement_basis = ordered_rows[0].statement_basis
    else:
        statement_basis = resolve_metric(metric_name).statement_basis
    return ordered_rows, metric_name, statement_basis


def _materialize_rollup_rows(
    statement: exp.Select,
    *,
    fact_rows: tuple[FinanceFactRow, ...],
) -> tuple[tuple[FinanceFactRow, ...], str, str]:
    metric_name = _extract_projected_literal(statement, "metric_name")
    metric_definition = resolve_metric(metric_name)
    input_metric_names = _extract_filter_values(statement, "metric_name")
    company_ids = _extract_filter_values(statement, "company_id")
    period_labels = _extract_filter_values(statement, "fiscal_period")
    require_segment = _requires_non_null(statement, "segment_name")
    statement_basis = _extract_projected_literal(statement, "statement_basis")
    selected_columns = _selected_columns(statement)
    grouped_rows: dict[tuple[str, str, str, str, str | None], list[FinanceFactRow]] = {}

    for row in fact_rows:
        if not _row_matches_filters(
            row,
            metric_names=input_metric_names,
            company_ids=company_ids,
            period_labels=period_labels,
            require_segment=require_segment,
        ):
            continue
        if row.metric_name not in metric_definition.rollup_inputs:
            continue
        key = (
            row.company_id,
            row.company_name,
            row.ticker,
            row.fiscal_period,
            row.segment_name if "segment_name" in selected_columns else None,
        )
        grouped_rows.setdefault(key, []).append(row)

    materialized_rows = tuple(
        FinanceFactRow(
            company_id=company_id,
            company_name=company_name,
            ticker=ticker,
            fiscal_period=fiscal_period,
            statement_basis=statement_basis,
            metric_name=metric_name,
            value=_calculate_rollup_value(metric_definition, rows),
            unit=rows[0].unit,
            scale=rows[0].scale,
            is_derived=True,
            segment_name=segment_name,
        )
        for (
            company_id,
            company_name,
            ticker,
            fiscal_period,
            segment_name,
        ), rows in grouped_rows.items()
    )
    ordered_rows = _sort_rows(materialized_rows, statement)
    limit = _extract_limit(statement)
    if limit is not None:
        ordered_rows = ordered_rows[:limit]

    return ordered_rows, metric_name, statement_basis


def _row_matches_filters(
    row: FinanceFactRow,
    *,
    metric_names: tuple[str, ...],
    company_ids: tuple[str, ...],
    period_labels: tuple[str, ...],
    require_segment: bool,
) -> bool:
    if metric_names and row.metric_name not in metric_names:
        return False
    if company_ids and row.company_id not in company_ids:
        return False
    if period_labels and row.fiscal_period not in period_labels:
        return False
    if require_segment and row.segment_name is None:
        return False
    return True


def _extract_filter_values(statement: exp.Select, column_name: str) -> tuple[str, ...]:
    normalized_column_name = column_name.lower()
    for where_clause in statement.find_all(exp.Where):
        for predicate in where_clause.this.find_all((exp.EQ, exp.In)):
            if not isinstance(predicate.this, exp.Column):
                continue
            if predicate.this.name.lower() != normalized_column_name:
                continue

            if isinstance(predicate, exp.EQ):
                return (_literal_to_string(predicate.expression),)
            return tuple(_literal_to_string(value) for value in predicate.expressions)
    return ()


def _extract_projected_literal(statement: exp.Select, alias: str) -> str:
    normalized_alias = alias.lower()
    for projection in statement.expressions:
        projection_name = projection.alias_or_name
        if projection_name is None or projection_name.lower() != normalized_alias:
            continue
        if isinstance(projection, exp.Alias) and isinstance(projection.this, exp.Literal):
            literal_value = projection.this.this
            if isinstance(literal_value, str):
                return literal_value
            raise KeyError(f"Unknown fixture SQL statement: {statement.sql(pretty=False)!r}")
    raise KeyError(f"Unknown fixture SQL statement: {statement.sql(pretty=False)!r}")


def _requires_non_null(statement: exp.Select, column_name: str) -> bool:
    return f"{column_name.lower()} is not null" in statement.sql(pretty=False).lower()


def _sort_rows(
    rows: tuple[FinanceFactRow, ...],
    statement: exp.Select,
) -> tuple[FinanceFactRow, ...]:
    period_labels = _extract_filter_values(statement, "fiscal_period")
    company_ids = _extract_filter_values(statement, "company_id")
    period_rank = {label: index for index, label in enumerate(period_labels)}
    company_rank = {company_id: index for index, company_id in enumerate(company_ids)}

    def sort_key(row: FinanceFactRow) -> tuple[object, ...]:
        if _is_ranking_query(statement):
            return (
                -row.value,
                period_rank.get(row.fiscal_period, len(period_rank)),
                company_rank.get(row.company_id, len(company_rank)),
                "" if row.segment_name is None else row.segment_name,
            )

        return (
            period_rank.get(row.fiscal_period, len(period_rank)),
            company_rank.get(row.company_id, len(company_rank)),
            "" if row.segment_name is None else row.segment_name,
        )

    return tuple(sorted(rows, key=sort_key))


def _is_ranking_query(statement: exp.Select) -> bool:
    return "order by value desc" in statement.sql(pretty=False).lower()


def _extract_limit(statement: exp.Select) -> int | None:
    normalized_statement = _normalize_sql(statement.sql(pretty=False))
    if " limit " not in normalized_statement:
        return None
    return int(normalized_statement.rsplit(" limit ", maxsplit=1)[1].split()[0])


def _literal_to_string(value: exp.Expression) -> str:
    if isinstance(value, exp.Literal):
        literal_value = value.this
        if isinstance(literal_value, str):
            return literal_value
    raise KeyError(f"Unsupported fixture SQL predicate: {value.sql(pretty=False)!r}")


def _calculate_rollup_value(
    metric_definition: ReportedMetricDefinition,
    rows: list[FinanceFactRow],
) -> NumericValue:
    if metric_definition.rollup_operator == "sum":
        return sum(row.value for row in rows)

    if metric_definition.rollup_operator == "difference":
        row_lookup = {row.metric_name: row.value for row in rows}
        positive_metric, negative_metric = metric_definition.rollup_inputs
        return row_lookup.get(positive_metric, 0) - row_lookup.get(negative_metric, 0)

    raise KeyError(f"Unsupported fixture rollup operator: {metric_definition.rollup_operator!r}")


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
