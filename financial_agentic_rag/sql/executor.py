from __future__ import annotations

from dataclasses import dataclass

from financial_agentic_rag.adapters.sql_fixture import FinanceFactRow, FixtureSqlWarehouseAdapter
from financial_agentic_rag.metrics.registry import ReportedMetricDefinition
from financial_agentic_rag.models import ScalarValue
from financial_agentic_rag.sql.planner import SqlPlan
from financial_agentic_rag.sql.renderer import render_sql
from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql


@dataclass(frozen=True, slots=True)
class SqlResultRow:
    row_id: str
    values: dict[str, ScalarValue]


@dataclass(frozen=True, slots=True)
class SqlExecutionResult:
    result_id: str
    query_hash: str
    sql: str
    columns: tuple[str, ...]
    units: dict[str, str]
    currency: str | None
    fiscal_labels: tuple[str, ...]
    rows: tuple[SqlResultRow, ...]


@dataclass(frozen=True, slots=True)
class _MaterializedRow:
    company_id: str
    company_name: str
    ticker: str
    fiscal_period: str
    statement_basis: str
    metric_name: str
    value: int | float
    unit: str
    scale: str
    is_derived: bool
    segment_name: str | None = None


class SqlExecutor:
    def __init__(self, *, warehouse: FixtureSqlWarehouseAdapter | None = None) -> None:
        self._warehouse = warehouse or FixtureSqlWarehouseAdapter()

    def execute(self, plan: SqlPlan) -> SqlExecutionResult:
        statement = render_sql(plan)
        validated = validate_sql(
            statement,
            context=SqlValidationContext(
                intent=plan.intent,
                require_company_constraint=plan.require_company_constraint,
                require_period_constraint=plan.require_period_constraint,
            ),
        )
        executed = self._warehouse.execute(statement)
        rows = tuple(_to_materialized_row(row) for row in executed.rows)
        result_id = f"result_{validated.query_hash[:12]}"
        result_rows = tuple(
            SqlResultRow(
                row_id=f"{result_id}_row_{index + 1:03d}",
                values=_project_row(row, executed.columns),
            )
            for index, row in enumerate(rows)
        )
        value_unit = executed.units.get("value") or _detect_value_unit(rows, metric=plan.metric)

        return SqlExecutionResult(
            result_id=result_id,
            query_hash=validated.query_hash,
            sql=statement,
            columns=executed.columns,
            units={"value": value_unit},
            currency=_infer_currency(value_unit, metric=plan.metric),
            fiscal_labels=_collect_fiscal_labels(result_rows),
            rows=result_rows,
        )


def _to_materialized_row(row: FinanceFactRow) -> _MaterializedRow:
    return _MaterializedRow(
        company_id=row.company_id,
        company_name=row.company_name,
        ticker=row.ticker,
        fiscal_period=row.fiscal_period,
        statement_basis=row.statement_basis,
        metric_name=row.metric_name,
        value=row.value,
        unit=row.unit,
        scale=row.scale,
        is_derived=row.is_derived,
        segment_name=row.segment_name,
    )


def _project_row(row: _MaterializedRow, columns: tuple[str, ...]) -> dict[str, ScalarValue]:
    values: dict[str, ScalarValue] = {}
    for column_name in columns:
        values[column_name] = getattr(row, column_name)
    return values


def _detect_value_unit(
    rows: tuple[_MaterializedRow, ...],
    *,
    metric: ReportedMetricDefinition,
) -> str:
    if rows:
        return rows[0].unit
    return metric.unit


def _infer_currency(value_unit: str, *, metric: ReportedMetricDefinition) -> str | None:
    if "usd" in value_unit.lower():
        return "USD"
    return metric.currency if metric.unit.lower().startswith("usd") else None


def _collect_fiscal_labels(rows: tuple[SqlResultRow, ...]) -> tuple[str, ...]:
    ordered_labels: list[str] = []
    for row in rows:
        fiscal_period = row.values.get("fiscal_period")
        if isinstance(fiscal_period, str) and fiscal_period not in ordered_labels:
            ordered_labels.append(fiscal_period)
    return tuple(ordered_labels)


__all__ = ["SqlExecutionResult", "SqlExecutor", "SqlResultRow"]
