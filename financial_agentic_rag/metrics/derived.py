from __future__ import annotations

from dataclasses import dataclass, field

from financial_agentic_rag.models import NumericValue
from financial_agentic_rag.sql.normalization import NormalizationOutcome

ALLOWED_DERIVED_STATUSES = frozenset({"ok", "not_computable", "clarification_required"})
SUPPORTED_DERIVED_METRICS = frozenset(
    {
        "yoy_growth_pct",
        "qoq_growth_pct",
        "gross_margin_pct",
        "operating_margin_pct",
        "free_cash_flow",
        "debt_to_equity",
        "working_capital_change",
        "inventory_vs_revenue_growth_pct",
    }
)


def _ensure_non_empty(field_name: str, value: str) -> str:
    normalized_value = value.strip()
    if not normalized_value:
        raise ValueError(f"{field_name} must not be blank.")
    return normalized_value


@dataclass(frozen=True, slots=True)
class DerivedMetricResult:
    metric_name: str
    status: str
    value: NumericValue | None = None
    unit: str | None = None
    scale: str | None = None
    statement_basis: str = "derived_metrics"
    is_derived: bool = True
    reason: str | None = None
    supporting_values: dict[str, NumericValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metric_name", _ensure_non_empty("metric_name", self.metric_name))
        normalized_status = _ensure_non_empty("status", self.status)
        if normalized_status not in ALLOWED_DERIVED_STATUSES:
            allowed_statuses = ", ".join(sorted(ALLOWED_DERIVED_STATUSES))
            raise ValueError(f"status must be one of {allowed_statuses}; got {self.status!r}.")
        object.__setattr__(self, "status", normalized_status)
        object.__setattr__(
            self,
            "statement_basis",
            _ensure_non_empty("statement_basis", self.statement_basis),
        )
        object.__setattr__(self, "supporting_values", dict(self.supporting_values))
        object.__setattr__(self, "reason", None if self.reason is None else self.reason.strip())


def compute_derived_metric(
    metric_name: str,
    *,
    current_period: NormalizationOutcome,
    prior_period: NormalizationOutcome | None = None,
    base_metric: str | None = None,
) -> DerivedMetricResult:
    normalized_metric_name = _ensure_non_empty("metric_name", metric_name)
    if normalized_metric_name not in SUPPORTED_DERIVED_METRICS:
        supported_metrics = ", ".join(sorted(SUPPORTED_DERIVED_METRICS))
        raise ValueError(
            f"metric_name must be one of {supported_metrics}; got {metric_name!r}."
        )

    outcome_issue = _outcome_issue(current_period=current_period, prior_period=prior_period)
    if outcome_issue is not None:
        return DerivedMetricResult(
            metric_name=normalized_metric_name,
            status=outcome_issue.status,
            reason=outcome_issue.reason,
        )

    if normalized_metric_name in {"yoy_growth_pct", "qoq_growth_pct"}:
        return _compute_growth_metric(
            normalized_metric_name,
            current_period=current_period,
            prior_period=prior_period,
            base_metric=base_metric,
        )
    if normalized_metric_name == "gross_margin_pct":
        return _compute_margin_metric(
            metric_name=normalized_metric_name,
            current_period=current_period,
            numerator=_difference(
                current_period,
                positive_metric="revenue",
                negative_metric="cost_of_revenue",
            ),
            denominator_metric="revenue",
        )
    if normalized_metric_name == "operating_margin_pct":
        return _compute_margin_metric(
            metric_name=normalized_metric_name,
            current_period=current_period,
            numerator=_required_value(current_period, "operating_income"),
            denominator_metric="revenue",
        )
    if normalized_metric_name == "free_cash_flow":
        return _compute_free_cash_flow(current_period)
    if normalized_metric_name == "debt_to_equity":
        return _compute_ratio(
            current_period,
            numerator_metric="total_debt",
            denominator_metric="total_equity",
        )
    if normalized_metric_name == "working_capital_change":
        return _compute_working_capital_change(current_period, prior_period)
    return _compute_inventory_vs_revenue_growth(current_period, prior_period)


@dataclass(frozen=True, slots=True)
class _OutcomeIssue:
    status: str
    reason: str | None


@dataclass(frozen=True, slots=True)
class _MetricValue:
    value: NumericValue
    unit: str
    scale: str


def _outcome_issue(
    *,
    current_period: NormalizationOutcome,
    prior_period: NormalizationOutcome | None,
) -> _OutcomeIssue | None:
    if current_period.status != "ok":
        return _OutcomeIssue(status=current_period.status, reason=current_period.reason)
    if prior_period is not None and prior_period.status != "ok":
        return _OutcomeIssue(status=prior_period.status, reason=prior_period.reason)
    return None


def _compute_growth_metric(
    metric_name: str,
    *,
    current_period: NormalizationOutcome,
    prior_period: NormalizationOutcome | None,
    base_metric: str | None,
) -> DerivedMetricResult:
    if prior_period is None:
        return _not_computable(metric_name, "A prior period is required to compute growth.")

    resolved_metric = _resolve_growth_metric(
        current_period=current_period,
        prior_period=prior_period,
        base_metric=base_metric,
    )
    if isinstance(resolved_metric, DerivedMetricResult):
        return resolved_metric

    current_value = _required_value(current_period, resolved_metric)
    if isinstance(current_value, DerivedMetricResult):
        return current_value
    prior_value = _required_value(prior_period, resolved_metric)
    if isinstance(prior_value, DerivedMetricResult):
        return prior_value

    growth_value = _percentage_change(
        metric_name=metric_name,
        current_value=current_value.value,
        prior_value=prior_value.value,
        denominator_label=resolved_metric,
    )
    if isinstance(growth_value, DerivedMetricResult):
        return growth_value

    return DerivedMetricResult(
        metric_name=metric_name,
        status="ok",
        value=growth_value,
        unit="percent",
        scale="percentage_points",
    )


def _resolve_growth_metric(
    *,
    current_period: NormalizationOutcome,
    prior_period: NormalizationOutcome,
    base_metric: str | None,
) -> str | DerivedMetricResult:
    if base_metric is not None:
        if base_metric in current_period.facts and base_metric in prior_period.facts:
            return base_metric
        return _not_computable(
            "growth_pct",
            f"{base_metric} is required in both periods to compute growth.",
        )

    common_metrics = tuple(
        sorted(set(current_period.facts).intersection(prior_period.facts))
    )
    if not common_metrics:
        return _not_computable("growth_pct", "No common metric is available across both periods.")
    if len(common_metrics) == 1:
        return common_metrics[0]
    if "revenue" in common_metrics:
        return "revenue"
    return _clarification_required(
        "growth_pct",
        "Multiple candidate metrics are available for growth; specify the base metric.",
    )


def _compute_margin_metric(
    *,
    metric_name: str,
    current_period: NormalizationOutcome,
    numerator: _MetricValue | DerivedMetricResult,
    denominator_metric: str,
) -> DerivedMetricResult:
    if isinstance(numerator, DerivedMetricResult):
        return numerator
    denominator = _required_value(current_period, denominator_metric)
    if isinstance(denominator, DerivedMetricResult):
        return denominator
    if denominator.value == 0:
        return _not_computable(metric_name, f"{denominator_metric} denominator is zero.")
    return DerivedMetricResult(
        metric_name=metric_name,
        status="ok",
        value=(numerator.value / denominator.value) * 100,
        unit="percent",
        scale="percentage_points",
    )


def _compute_free_cash_flow(current_period: NormalizationOutcome) -> DerivedMetricResult:
    operating_cash_flow = _required_value(current_period, "operating_cash_flow")
    if isinstance(operating_cash_flow, DerivedMetricResult):
        return operating_cash_flow
    capital_expenditures = _required_value(current_period, "capital_expenditures")
    if isinstance(capital_expenditures, DerivedMetricResult):
        return capital_expenditures
    return DerivedMetricResult(
        metric_name="free_cash_flow",
        status="ok",
        value=operating_cash_flow.value - capital_expenditures.value,
        unit=operating_cash_flow.unit,
        scale=operating_cash_flow.scale,
    )


def _compute_ratio(
    current_period: NormalizationOutcome,
    *,
    numerator_metric: str,
    denominator_metric: str,
) -> DerivedMetricResult:
    numerator = _required_value(current_period, numerator_metric)
    if isinstance(numerator, DerivedMetricResult):
        return numerator
    denominator = _required_value(current_period, denominator_metric)
    if isinstance(denominator, DerivedMetricResult):
        return denominator
    if denominator.value == 0:
        return _not_computable("debt_to_equity", f"{denominator_metric} denominator is zero.")
    return DerivedMetricResult(
        metric_name="debt_to_equity",
        status="ok",
        value=numerator.value / denominator.value,
        unit="ratio",
        scale="ones",
    )


def _compute_working_capital_change(
    current_period: NormalizationOutcome,
    prior_period: NormalizationOutcome | None,
) -> DerivedMetricResult:
    if prior_period is None:
        return _not_computable(
            "working_capital_change",
            "A prior period is required to compute working capital change.",
        )
    current_working_capital = _required_value(current_period, "working_capital")
    if isinstance(current_working_capital, DerivedMetricResult):
        return current_working_capital
    prior_working_capital = _required_value(prior_period, "working_capital")
    if isinstance(prior_working_capital, DerivedMetricResult):
        return prior_working_capital
    return DerivedMetricResult(
        metric_name="working_capital_change",
        status="ok",
        value=current_working_capital.value - prior_working_capital.value,
        unit=current_working_capital.unit,
        scale=current_working_capital.scale,
    )


def _compute_inventory_vs_revenue_growth(
    current_period: NormalizationOutcome,
    prior_period: NormalizationOutcome | None,
) -> DerivedMetricResult:
    if prior_period is None:
        return _not_computable(
            "inventory_vs_revenue_growth_pct",
            "A prior period is required to compare inventory and revenue growth.",
        )
    current_inventory = _required_value(current_period, "inventory")
    if isinstance(current_inventory, DerivedMetricResult):
        return current_inventory
    prior_inventory = _required_value(prior_period, "inventory")
    if isinstance(prior_inventory, DerivedMetricResult):
        return prior_inventory
    current_revenue = _required_value(current_period, "revenue")
    if isinstance(current_revenue, DerivedMetricResult):
        return current_revenue
    prior_revenue = _required_value(prior_period, "revenue")
    if isinstance(prior_revenue, DerivedMetricResult):
        return prior_revenue

    inventory_growth = _percentage_change(
        metric_name="inventory_vs_revenue_growth_pct",
        current_value=current_inventory.value,
        prior_value=prior_inventory.value,
        denominator_label="inventory",
    )
    if isinstance(inventory_growth, DerivedMetricResult):
        return inventory_growth
    revenue_growth = _percentage_change(
        metric_name="inventory_vs_revenue_growth_pct",
        current_value=current_revenue.value,
        prior_value=prior_revenue.value,
        denominator_label="revenue",
    )
    if isinstance(revenue_growth, DerivedMetricResult):
        return revenue_growth

    return DerivedMetricResult(
        metric_name="inventory_vs_revenue_growth_pct",
        status="ok",
        value=inventory_growth - revenue_growth,
        unit="percent",
        scale="percentage_points",
        supporting_values={
            "inventory_growth_pct": inventory_growth,
            "revenue_growth_pct": revenue_growth,
        },
    )


def _required_value(
    outcome: NormalizationOutcome,
    metric_name: str,
) -> _MetricValue | DerivedMetricResult:
    fact = outcome.facts.get(metric_name)
    if fact is None:
        return _not_computable(metric_name, f"{metric_name} is required to compute the metric.")
    return _MetricValue(value=fact.value, unit=fact.unit, scale=fact.scale)


def _difference(
    outcome: NormalizationOutcome,
    *,
    positive_metric: str,
    negative_metric: str,
) -> _MetricValue | DerivedMetricResult:
    positive_value = _required_value(outcome, positive_metric)
    if isinstance(positive_value, DerivedMetricResult):
        return positive_value
    negative_value = _required_value(outcome, negative_metric)
    if isinstance(negative_value, DerivedMetricResult):
        return negative_value
    return _MetricValue(
        value=positive_value.value - negative_value.value,
        unit=positive_value.unit,
        scale=positive_value.scale,
    )


def _percentage_change(
    *,
    metric_name: str,
    current_value: NumericValue,
    prior_value: NumericValue,
    denominator_label: str,
) -> NumericValue | DerivedMetricResult:
    if prior_value == 0:
        return _not_computable(metric_name, f"{denominator_label} denominator is zero.")
    return ((current_value - prior_value) / prior_value) * 100


def _not_computable(metric_name: str, reason: str) -> DerivedMetricResult:
    return DerivedMetricResult(metric_name=metric_name, status="not_computable", reason=reason)


def _clarification_required(metric_name: str, reason: str) -> DerivedMetricResult:
    return DerivedMetricResult(
        metric_name=metric_name,
        status="clarification_required",
        reason=reason,
    )


__all__ = ["DerivedMetricResult", "SUPPORTED_DERIVED_METRICS", "compute_derived_metric"]
