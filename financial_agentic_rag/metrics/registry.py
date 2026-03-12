from __future__ import annotations

import re
from dataclasses import dataclass


def _ensure_non_empty(field_name: str, value: str) -> str:
    normalized_value = value.strip()
    if not normalized_value:
        raise ValueError(f"{field_name} must not be blank.")
    return normalized_value


def _normalize_metric_alias(value: str) -> str:
    lowered_value = value.lower().strip()
    alphanumeric_value = re.sub(r"[^a-z0-9]+", " ", lowered_value)
    return " ".join(alphanumeric_value.split())


@dataclass(frozen=True, slots=True)
class ReportedMetricDefinition:
    canonical_name: str
    statement_basis: str
    unit: str
    currency: str | None = "USD"
    aliases: tuple[str, ...] = ()
    rollup_inputs: tuple[str, ...] = ()
    rollup_operator: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "canonical_name",
            _ensure_non_empty("canonical_name", self.canonical_name),
        )
        object.__setattr__(
            self,
            "statement_basis",
            _ensure_non_empty("statement_basis", self.statement_basis),
        )
        object.__setattr__(self, "unit", _ensure_non_empty("unit", self.unit))
        object.__setattr__(
            self,
            "aliases",
            tuple(_ensure_non_empty("aliases", alias) for alias in self.aliases),
        )
        object.__setattr__(
            self,
            "rollup_inputs",
            tuple(_ensure_non_empty("rollup_inputs", item) for item in self.rollup_inputs),
        )
        if self.rollup_inputs and self.rollup_operator is None:
            raise ValueError("rollup_operator is required when rollup_inputs are configured.")

    @property
    def is_rollup(self) -> bool:
        return bool(self.rollup_inputs)


REPORTED_METRIC_REGISTRY: dict[str, ReportedMetricDefinition] = {
    "revenue": ReportedMetricDefinition(
        canonical_name="revenue",
        statement_basis="income_statement",
        unit="usd",
        aliases=("sales", "net sales", "total revenue"),
    ),
    "cost_of_revenue": ReportedMetricDefinition(
        canonical_name="cost_of_revenue",
        statement_basis="income_statement",
        unit="usd",
        aliases=("cogs", "cost of sales", "cost of goods sold"),
    ),
    "operating_income": ReportedMetricDefinition(
        canonical_name="operating_income",
        statement_basis="income_statement",
        unit="usd",
        aliases=("operating profit", "ebit"),
    ),
    "operating_cash_flow": ReportedMetricDefinition(
        canonical_name="operating_cash_flow",
        statement_basis="cash_flow_statement",
        unit="usd",
        aliases=(
            "cash from operations",
            "cash flow from operations",
            "cash flow from operating activities",
        ),
    ),
    "capital_expenditures": ReportedMetricDefinition(
        canonical_name="capital_expenditures",
        statement_basis="cash_flow_statement",
        unit="usd",
        aliases=("capex", "capital expenditure", "capital spending"),
    ),
    "free_cash_flow": ReportedMetricDefinition(
        canonical_name="free_cash_flow",
        statement_basis="cash_flow_statement",
        unit="usd",
        aliases=("fcf", "free cash flow"),
        rollup_inputs=("operating_cash_flow", "capital_expenditures"),
        rollup_operator="difference",
    ),
    "short_term_debt": ReportedMetricDefinition(
        canonical_name="short_term_debt",
        statement_basis="balance_sheet",
        unit="usd",
        aliases=("current debt",),
    ),
    "long_term_debt": ReportedMetricDefinition(
        canonical_name="long_term_debt",
        statement_basis="balance_sheet",
        unit="usd",
        aliases=("lt debt", "long term debt", "noncurrent debt"),
    ),
    "total_debt": ReportedMetricDefinition(
        canonical_name="total_debt",
        statement_basis="balance_sheet",
        unit="usd",
        aliases=("debt", "gross debt"),
        rollup_inputs=("short_term_debt", "long_term_debt"),
        rollup_operator="sum",
    ),
    "total_equity": ReportedMetricDefinition(
        canonical_name="total_equity",
        statement_basis="balance_sheet",
        unit="usd",
        aliases=(
            "equity",
            "shareholder equity",
            "shareholders equity",
            "stockholder equity",
            "stockholders equity",
        ),
    ),
    "inventory": ReportedMetricDefinition(
        canonical_name="inventory",
        statement_basis="balance_sheet",
        unit="usd",
        aliases=("inventories",),
    ),
    "current_assets": ReportedMetricDefinition(
        canonical_name="current_assets",
        statement_basis="balance_sheet",
        unit="usd",
        aliases=("current asset", "assets current"),
    ),
    "current_liabilities": ReportedMetricDefinition(
        canonical_name="current_liabilities",
        statement_basis="balance_sheet",
        unit="usd",
        aliases=("current liability", "liabilities current"),
    ),
    "working_capital": ReportedMetricDefinition(
        canonical_name="working_capital",
        statement_basis="balance_sheet",
        unit="usd",
        aliases=("net working capital", "working capital"),
        rollup_inputs=("current_assets", "current_liabilities"),
        rollup_operator="difference",
    ),
    "gross_margin_pct": ReportedMetricDefinition(
        canonical_name="gross_margin_pct",
        statement_basis="income_statement",
        unit="percent",
        currency=None,
        aliases=("gross margin", "gross margin percent", "gross margin percentage"),
    ),
}


_ALIASES_TO_METRIC: dict[str, str] = {}
for metric_name, metric_definition in REPORTED_METRIC_REGISTRY.items():
    for alias in (metric_name, metric_definition.canonical_name, *metric_definition.aliases):
        _ALIASES_TO_METRIC[_normalize_metric_alias(alias)] = metric_name


def resolve_metric(value: str) -> ReportedMetricDefinition:
    metric_key = _ALIASES_TO_METRIC.get(_normalize_metric_alias(value))
    if metric_key is None:
        raise ValueError(f"Unsupported reported metric: {value!r}.")
    return REPORTED_METRIC_REGISTRY[metric_key]


__all__ = ["REPORTED_METRIC_REGISTRY", "ReportedMetricDefinition", "resolve_metric"]
