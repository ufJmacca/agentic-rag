from __future__ import annotations

from dataclasses import dataclass, field, replace

from financial_agentic_rag.models import NumericValue
from financial_agentic_rag.sql.restatements import resolve_restatement_rows

ALLOWED_NORMALIZATION_STATUSES = frozenset({"ok", "not_computable", "clarification_required"})
MODELED_METRIC_PREFERENCE = frozenset({"total_debt", "working_capital"})
_SCALAR_SCALE_FACTORS = {
    "ones": 1,
    "actual": 1,
    "raw": 1,
    "thousands": 1_000,
    "millions": 1_000_000,
    "billions": 1_000_000_000,
}
_NON_SCALAR_SCALES = frozenset({"percentage_points", "ratio"})


def _ensure_non_empty(field_name: str, value: str) -> str:
    normalized_value = value.strip()
    if not normalized_value:
        raise ValueError(f"{field_name} must not be blank.")
    return normalized_value


def _ensure_numeric_value(field_name: str, value: NumericValue) -> NumericValue:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric.")
    return value


@dataclass(frozen=True, slots=True)
class MetricFact:
    metric_name: str
    value: NumericValue
    unit: str
    scale: str
    statement_basis: str
    is_derived: bool = False
    is_restatement: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metric_name", _ensure_non_empty("metric_name", self.metric_name))
        _ensure_numeric_value("value", self.value)
        object.__setattr__(self, "unit", _ensure_non_empty("unit", self.unit).lower())
        object.__setattr__(self, "scale", _ensure_non_empty("scale", self.scale).lower())
        object.__setattr__(
            self,
            "statement_basis",
            _ensure_non_empty("statement_basis", self.statement_basis),
        )


@dataclass(frozen=True, slots=True)
class NormalizationOutcome:
    status: str
    facts: dict[str, MetricFact] = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self) -> None:
        normalized_status = _ensure_non_empty("status", self.status)
        if normalized_status not in ALLOWED_NORMALIZATION_STATUSES:
            allowed_statuses = ", ".join(sorted(ALLOWED_NORMALIZATION_STATUSES))
            raise ValueError(f"status must be one of {allowed_statuses}; got {self.status!r}.")
        object.__setattr__(self, "status", normalized_status)
        object.__setattr__(self, "facts", dict(self.facts))
        object.__setattr__(self, "reason", None if self.reason is None else self.reason.strip())


@dataclass(frozen=True, slots=True)
class _MetricSelection:
    status: str
    fact: MetricFact | None = None
    reason: str | None = None


def normalize_metric_facts(
    rows: tuple[MetricFact, ...] | list[MetricFact],
) -> NormalizationOutcome:
    row_tuple = tuple(rows)
    if not row_tuple:
        return NormalizationOutcome(
            status="not_computable",
            reason="No numeric facts were available for normalization.",
        )

    grouped_rows: dict[str, list[MetricFact]] = {}
    for row in row_tuple:
        try:
            normalized_row = _normalize_fact(row)
        except ValueError as exc:
            return NormalizationOutcome(status="clarification_required", reason=str(exc))
        grouped_rows.setdefault(normalized_row.metric_name, []).append(normalized_row)

    selected_facts: dict[str, MetricFact] = {}
    for metric_name, metric_rows in grouped_rows.items():
        restatement_resolution = resolve_restatement_rows(metric_rows)
        if restatement_resolution.status != "ok":
            return NormalizationOutcome(
                status=restatement_resolution.status,
                reason=restatement_resolution.reason,
            )

        selection = _select_metric_fact(metric_name, restatement_resolution.rows)
        if selection.status != "ok":
            return NormalizationOutcome(status=selection.status, reason=selection.reason)
        assert selection.fact is not None
        selected_facts[metric_name] = selection.fact

    return NormalizationOutcome(status="ok", facts=selected_facts)


def _normalize_fact(row: MetricFact) -> MetricFact:
    normalized_unit = _normalize_unit(row.unit)
    normalized_scale = row.scale
    normalized_value: NumericValue = row.value

    if normalized_scale in _SCALAR_SCALE_FACTORS:
        normalized_value = row.value * _SCALAR_SCALE_FACTORS[normalized_scale]
        normalized_scale = "ones"
    elif normalized_scale == "percentage_points":
        normalized_unit = "percent"
    elif normalized_scale == "ratio":
        normalized_unit = "ratio"
        normalized_scale = "ones"
    elif normalized_scale not in _NON_SCALAR_SCALES:
        raise ValueError(f"Unsupported scale {row.scale!r} for metric {row.metric_name}.")

    if row.metric_name == "capital_expenditures":
        normalized_value = abs(normalized_value)

    return replace(
        row,
        value=normalized_value,
        unit=normalized_unit,
        scale=normalized_scale,
    )


def _normalize_unit(unit: str) -> str:
    normalized_unit = unit.lower().strip()
    if normalized_unit.startswith("usd"):
        return "usd"
    if normalized_unit in {"percent", "percentage", "percentage_points"}:
        return "percent"
    if normalized_unit in {"ratio", "x", "multiple"}:
        return "ratio"
    return normalized_unit


def _select_metric_fact(metric_name: str, rows: tuple[MetricFact, ...]) -> _MetricSelection:
    if not rows:
        return _MetricSelection(
            status="not_computable",
            reason=f"No normalized facts remained for {metric_name}.",
        )

    candidate_rows = rows
    if metric_name in MODELED_METRIC_PREFERENCE:
        modeled_rows = tuple(row for row in candidate_rows if not row.is_derived)
        if modeled_rows:
            candidate_rows = modeled_rows

    first_row = candidate_rows[0]
    if all(_facts_equivalent(first_row, row) for row in candidate_rows[1:]):
        return _MetricSelection(status="ok", fact=first_row)

    return _MetricSelection(
        status="clarification_required",
        reason=f"Conflicting normalized values remain for {metric_name}.",
    )


def _facts_equivalent(left: MetricFact, right: MetricFact) -> bool:
    return (
        left.metric_name == right.metric_name
        and left.value == right.value
        and left.unit == right.unit
        and left.scale == right.scale
        and left.is_derived == right.is_derived
    )


__all__ = ["MetricFact", "NormalizationOutcome", "normalize_metric_facts"]
