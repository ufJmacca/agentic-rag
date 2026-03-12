from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from financial_agentic_rag.metrics.registry import ReportedMetricDefinition, resolve_metric

DEFAULT_RESULT_COLUMNS = (
    "company_id",
    "company_name",
    "ticker",
    "fiscal_period",
    "statement_basis",
    "metric_name",
    "value",
    "unit",
    "scale",
    "is_derived",
)
ALLOWED_DIMENSIONS = frozenset({"segment_name"})
ALLOWED_SQL_INTENTS = frozenset({"trend", "ranking", "point_in_time"})
FINANCE_TABLE_NAME = "finance_v1.finance_facts"


def _ensure_non_empty(value: str, field_name: str) -> str:
    normalized_value = value.strip()
    if not normalized_value:
        raise ValueError(f"{field_name} must not be blank.")
    return normalized_value


@dataclass(frozen=True, slots=True)
class SqlPlan:
    metric: ReportedMetricDefinition
    intent: str
    company_ids: tuple[str, ...]
    period_labels: tuple[str, ...]
    select_columns: tuple[str, ...]
    table_name: str = FINANCE_TABLE_NAME
    dimension: str | None = None
    limit: int | None = None

    def __post_init__(self) -> None:
        normalized_intent = _ensure_non_empty(self.intent, "intent")
        if normalized_intent not in ALLOWED_SQL_INTENTS:
            allowed_intents = ", ".join(sorted(ALLOWED_SQL_INTENTS))
            raise ValueError(f"intent must be one of {allowed_intents}; got {self.intent!r}.")
        object.__setattr__(self, "intent", normalized_intent)

        object.__setattr__(
            self,
            "company_ids",
            tuple(_ensure_non_empty(item, "company_ids") for item in self.company_ids),
        )
        object.__setattr__(
            self,
            "period_labels",
            tuple(_ensure_non_empty(item, "period_labels") for item in self.period_labels),
        )
        object.__setattr__(
            self,
            "select_columns",
            tuple(_ensure_non_empty(item, "select_columns") for item in self.select_columns),
        )
        object.__setattr__(self, "table_name", _ensure_non_empty(self.table_name, "table_name"))

        if self.dimension is not None:
            normalized_dimension = _ensure_non_empty(self.dimension, "dimension")
            if normalized_dimension not in ALLOWED_DIMENSIONS:
                allowed_dimensions = ", ".join(sorted(ALLOWED_DIMENSIONS))
                raise ValueError(
                    f"dimension must be one of {allowed_dimensions}; got {self.dimension!r}."
                )
            object.__setattr__(self, "dimension", normalized_dimension)

        if self.limit is not None and self.limit <= 0:
            raise ValueError("limit must be greater than zero when provided.")

    @property
    def metric_name(self) -> str:
        return self.metric.canonical_name

    @property
    def statement_basis(self) -> str:
        return self.metric.statement_basis

    @property
    def require_company_constraint(self) -> bool:
        return self.intent in {"trend", "point_in_time"} or bool(self.company_ids)

    @property
    def require_period_constraint(self) -> bool:
        return self.intent == "ranking" or bool(self.period_labels)


def build_sql_plan(
    *,
    metric_name: str,
    intent: str,
    company_ids: Sequence[str] = (),
    period_labels: Sequence[str] = (),
    limit: int | None = None,
    dimension: str | None = None,
) -> SqlPlan:
    metric = resolve_metric(metric_name)
    select_columns = DEFAULT_RESULT_COLUMNS + ((dimension,) if dimension is not None else ())
    effective_limit = 10 if intent == "ranking" and limit is None else limit

    return SqlPlan(
        metric=metric,
        intent=intent,
        company_ids=tuple(company_ids),
        period_labels=tuple(period_labels),
        select_columns=select_columns,
        dimension=dimension,
        limit=effective_limit,
    )


__all__ = [
    "ALLOWED_SQL_INTENTS",
    "DEFAULT_RESULT_COLUMNS",
    "FINANCE_TABLE_NAME",
    "SqlPlan",
    "build_sql_plan",
]
