from __future__ import annotations

from collections import defaultdict

from financial_agentic_rag.sql.executor import SqlExecutionResult, SqlResultRow

from financial_agentic_rag.synthesis.grounding import build_sql_cell_ref


def build_a2ui_payload(sql_result: SqlExecutionResult | None) -> dict[str, object] | None:
    if sql_result is None:
        return None

    components: list[dict[str, object]] = [_build_table_component(sql_result)]
    if _supports_kpi_card(sql_result):
        components.append(_build_kpi_card_component(sql_result))
    elif _supports_bar_chart(sql_result):
        components.append(_build_bar_chart_component(sql_result))
    elif _supports_line_chart(sql_result):
        components.append(_build_line_chart_component(sql_result))

    return {"version": "0.9", "components": components}


def _build_table_component(sql_result: SqlExecutionResult) -> dict[str, object]:
    return {
        "component_id": f"table:{sql_result.result_id}",
        "kind": "table",
        "title": f"{_metric_title(sql_result)} Results",
        "source": _source(sql_result),
        "columns": [
            {
                "key": column_name,
                "label": _humanize(column_name),
                **(
                    {"unit": sql_result.units["value"]}
                    if column_name == "value" and "value" in sql_result.units
                    else {}
                ),
            }
            for column_name in sql_result.columns
        ],
        "rows": [
            {
                "row_id": row.row_id,
                "cells": dict(row.values),
            }
            for row in sql_result.rows
        ],
    }


def _build_kpi_card_component(sql_result: SqlExecutionResult) -> dict[str, object]:
    row = sql_result.rows[0]
    value = row.values["value"]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("KPI card requires a numeric value cell.")
    fiscal_period = row.values.get("fiscal_period")
    metric_name = _metric_name(sql_result)
    return {
        "component_id": f"kpi_card:{sql_result.result_id}",
        "kind": "kpi_card",
        "title": _humanize(metric_name),
        "source": _source(sql_result),
        "metric": metric_name,
        "value": value,
        "unit": sql_result.units.get("value", ""),
        "period_label": fiscal_period if isinstance(fiscal_period, str) else "",
        "sql_cell_ref": build_sql_cell_ref(sql_result.result_id, row.row_id, "value"),
    }


def _build_line_chart_component(sql_result: SqlExecutionResult) -> dict[str, object]:
    metric_name = _metric_name(sql_result)
    series = _line_chart_series(sql_result)
    return {
        "component_id": f"line_chart:{sql_result.result_id}",
        "kind": "line_chart",
        "title": f"{_humanize(metric_name)} Trend",
        "source": _source(sql_result),
        "x_axis": {"key": "fiscal_period", "label": _humanize("fiscal_period")},
        "y_axis": {
            "key": "value",
            "label": _humanize(metric_name),
            "unit": sql_result.units.get("value", ""),
        },
        "series": series,
    }


def _build_bar_chart_component(sql_result: SqlExecutionResult) -> dict[str, object]:
    category_key = _categorical_key(sql_result)
    if category_key is None:
        raise ValueError("Bar chart requires a categorical grouping column.")
    metric_name = _metric_name(sql_result)
    bars = []
    for row in sql_result.rows:
        category = row.values.get(category_key)
        value = row.values.get("value")
        if isinstance(category, str) and not isinstance(value, bool) and isinstance(value, int | float):
            bars.append(
                {
                    "category": category,
                    "value": value,
                    "sql_cell_ref": build_sql_cell_ref(sql_result.result_id, row.row_id, "value"),
                }
            )

    return {
        "component_id": f"bar_chart:{sql_result.result_id}",
        "kind": "bar_chart",
        "title": f"{_humanize(metric_name)} by {_humanize(category_key)}",
        "source": _source(sql_result),
        "x_axis": {"key": category_key, "label": _humanize(category_key)},
        "y_axis": {
            "key": "value",
            "label": _humanize(metric_name),
            "unit": sql_result.units.get("value", ""),
        },
        "bars": bars,
    }


def _supports_kpi_card(sql_result: SqlExecutionResult) -> bool:
    return len(sql_result.rows) == 1 and _has_numeric_values(sql_result.rows)


def _supports_line_chart(sql_result: SqlExecutionResult) -> bool:
    if not _has_numeric_values(sql_result.rows):
        return False
    if "fiscal_period" not in sql_result.columns:
        return False
    fiscal_periods = {
        row.values["fiscal_period"]
        for row in sql_result.rows
        if isinstance(row.values.get("fiscal_period"), str)
    }
    return len(fiscal_periods) >= 2


def _supports_bar_chart(sql_result: SqlExecutionResult) -> bool:
    if not _has_numeric_values(sql_result.rows):
        return False
    if _categorical_key(sql_result) is None:
        return False
    fiscal_periods = {
        row.values["fiscal_period"]
        for row in sql_result.rows
        if isinstance(row.values.get("fiscal_period"), str)
    }
    return len(fiscal_periods) == 1 and len(sql_result.rows) >= 2


def _line_chart_series(sql_result: SqlExecutionResult) -> list[dict[str, object]]:
    metric_name = _metric_name(sql_result)
    category_key = _categorical_key(sql_result)
    if category_key is None or category_key == "fiscal_period":
        return [
            {
                "series_id": metric_name,
                "label": _humanize(metric_name),
                "points": _build_points(sql_result.rows, sql_result),
            }
        ]

    grouped_rows: dict[str, list[SqlResultRow]] = defaultdict(list)
    for row in sql_result.rows:
        category = row.values.get(category_key)
        if isinstance(category, str):
            grouped_rows[category].append(row)

    return [
        {
            "series_id": category,
            "label": category,
            "points": _build_points(rows, sql_result),
        }
        for category, rows in grouped_rows.items()
    ]


def _build_points(
    rows: list[SqlResultRow] | tuple[SqlResultRow, ...],
    sql_result: SqlExecutionResult,
) -> list[dict[str, object]]:
    points: list[dict[str, object]] = []
    for row in rows:
        label = row.values.get("fiscal_period")
        value = row.values.get("value")
        if isinstance(label, str) and not isinstance(value, bool) and isinstance(value, int | float):
            points.append(
                {
                    "label": label,
                    "value": value,
                    "sql_cell_ref": build_sql_cell_ref(
                        sql_result.result_id,
                        row.row_id,
                        "value",
                    ),
                }
            )
    return points


def _metric_name(sql_result: SqlExecutionResult) -> str:
    for row in sql_result.rows:
        metric_name = row.values.get("metric_name")
        if isinstance(metric_name, str) and metric_name.strip():
            return metric_name
    return "value"


def _metric_title(sql_result: SqlExecutionResult) -> str:
    return _humanize(_metric_name(sql_result))


def _categorical_key(sql_result: SqlExecutionResult) -> str | None:
    for candidate in ("segment_name", "company_name", "ticker", "company_id"):
        if candidate not in sql_result.columns:
            continue
        distinct_values = {
            row.values.get(candidate)
            for row in sql_result.rows
            if isinstance(row.values.get(candidate), str)
        }
        if len(distinct_values) >= 2:
            return candidate
    return None


def _has_numeric_values(rows: tuple[SqlResultRow, ...]) -> bool:
    return all(
        not isinstance(row.values.get("value"), bool)
        and isinstance(row.values.get("value"), int | float)
        for row in rows
    )


def _humanize(value: str) -> str:
    return " ".join(part.capitalize() for part in value.split("_"))


def _source(sql_result: SqlExecutionResult) -> dict[str, str]:
    return {
        "sql_result_id": sql_result.result_id,
        "query_hash": sql_result.query_hash,
    }


__all__ = ["build_a2ui_payload"]
