from __future__ import annotations

from financial_agentic_rag.sql.planner import SqlPlan


def render_sql(plan: SqlPlan) -> str:
    if plan.metric.is_rollup:
        return _render_rollup_sql(plan)
    return _render_reported_metric_sql(plan)


def _render_reported_metric_sql(plan: SqlPlan) -> str:
    where_clauses = _render_base_filters(
        metric_names=(plan.metric_name,),
        company_ids=plan.company_ids,
        period_labels=plan.period_labels,
        require_dimension=plan.dimension,
    )
    lines = [
        f"SELECT {', '.join(plan.select_columns)}",
        f"FROM {plan.table_name}",
        f"WHERE {' AND '.join(where_clauses)}",
        f"ORDER BY {_render_order_by(plan)}",
    ]
    if plan.limit is not None:
        lines.append(f"LIMIT {plan.limit}")
    return "\n".join(lines)


def _render_rollup_sql(plan: SqlPlan) -> str:
    assert plan.metric.rollup_operator is not None
    group_columns = [
        "company_id",
        "company_name",
        "ticker",
        "fiscal_period",
    ]
    if plan.dimension is not None:
        group_columns.append(plan.dimension)

    input_filters = _render_base_filters(
        metric_names=plan.metric.rollup_inputs,
        company_ids=plan.company_ids,
        period_labels=plan.period_labels,
        require_dimension=plan.dimension,
    )
    lines = [
        "WITH metric_inputs AS (",
        "  SELECT company_id, company_name, ticker, fiscal_period, statement_basis, "
        "metric_name, value, unit, scale, is_derived"
        + (f", {plan.dimension}" if plan.dimension is not None else ""),
        f"  FROM {plan.table_name}",
        f"  WHERE {' AND '.join(input_filters)}",
        ")",
        "SELECT "
        + ", ".join(group_columns)
        + f", '{plan.statement_basis}' AS statement_basis"
        + f", '{plan.metric_name}' AS metric_name"
        + f", {_render_rollup_value_expression(plan)} AS value"
        + ", MAX(unit) AS unit"
        + ", MAX(scale) AS scale"
        + ", TRUE AS is_derived",
        "FROM metric_inputs",
        f"GROUP BY {', '.join(group_columns)}",
        f"ORDER BY {_render_order_by(plan)}",
    ]
    if plan.limit is not None:
        lines.append(f"LIMIT {plan.limit}")
    return "\n".join(lines)


def _render_base_filters(
    *,
    metric_names: tuple[str, ...],
    company_ids: tuple[str, ...],
    period_labels: tuple[str, ...],
    require_dimension: str | None,
) -> list[str]:
    where_clauses = [_render_in_filter("metric_name", metric_names)]
    if company_ids:
        where_clauses.append(_render_in_filter("company_id", company_ids))
    if period_labels:
        where_clauses.append(_render_in_filter("fiscal_period", period_labels))
    if require_dimension is not None:
        where_clauses.append(f"{require_dimension} IS NOT NULL")
    return where_clauses


def _render_in_filter(column_name: str, values: tuple[str, ...]) -> str:
    if len(values) == 1:
        return f"{column_name} = {_render_string_literal(values[0])}"
    rendered_values = ", ".join(_render_string_literal(value) for value in values)
    return f"{column_name} IN ({rendered_values})"


def _render_string_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _render_rollup_value_expression(plan: SqlPlan) -> str:
    if plan.metric.rollup_operator == "sum":
        return "SUM(value)"

    if plan.metric.rollup_operator == "difference":
        positive_metric, negative_metric = plan.metric.rollup_inputs
        return (
            "SUM(CASE "
            f"WHEN metric_name = '{positive_metric}' THEN value "
            f"WHEN metric_name = '{negative_metric}' THEN -value "
            "ELSE 0 END)"
        )

    raise ValueError(f"Unsupported rollup operator: {plan.metric.rollup_operator!r}.")


def _render_order_by(plan: SqlPlan) -> str:
    if plan.intent == "ranking":
        order_by = ["value DESC", "company_id ASC", "fiscal_period DESC"]
        if plan.dimension is not None:
            order_by.append(f"{plan.dimension} ASC")
        return ", ".join(order_by)

    order_by = ["fiscal_period DESC", "company_id ASC"]
    if plan.dimension is not None:
        order_by.append(f"{plan.dimension} ASC")
    return ", ".join(order_by)


__all__ = ["render_sql"]
