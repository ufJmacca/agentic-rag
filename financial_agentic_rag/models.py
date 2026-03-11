from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import TypeAlias

from .contracts import (
    ALLOWED_CLAIM_TYPES,
    ALLOWED_ROUTES,
    ALLOWED_STATUSES,
    FILINGS_CONTRACT_ID,
    FINANCE_CONTRACT_ID,
    ensure_allowed,
    ensure_contract,
)

ScalarValue: TypeAlias = str | int | float | bool | None
NumericValue: TypeAlias = int | float


def _ensure_non_empty(field_name: str, value: str) -> str:
    normalized_value = value.strip()
    if not normalized_value:
        raise ValueError(f"{field_name} must not be blank.")
    return normalized_value


def _ensure_optional_non_empty(field_name: str, value: str | None) -> str | None:
    if value is None:
        return None
    return _ensure_non_empty(field_name, value)


def _ensure_numeric_value(field_name: str, value: NumericValue) -> NumericValue:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a numeric value.")
    return value


@dataclass(frozen=True, slots=True)
class AgentRequest:
    question: str
    session_id: str | None = None
    requested_company: str | None = None
    requested_period: str | None = None
    include_debug: bool = False
    finance_contract: str = FINANCE_CONTRACT_ID
    filings_contract: str = FILINGS_CONTRACT_ID

    def __post_init__(self) -> None:
        object.__setattr__(self, "question", _ensure_non_empty("question", self.question))
        object.__setattr__(
            self,
            "session_id",
            _ensure_optional_non_empty("session_id", self.session_id),
        )
        object.__setattr__(
            self,
            "requested_company",
            _ensure_optional_non_empty("requested_company", self.requested_company),
        )
        object.__setattr__(
            self,
            "requested_period",
            _ensure_optional_non_empty("requested_period", self.requested_period),
        )
        object.__setattr__(
            self,
            "finance_contract",
            ensure_contract("finance_contract", self.finance_contract, FINANCE_CONTRACT_ID),
        )
        object.__setattr__(
            self,
            "filings_contract",
            ensure_contract("filings_contract", self.filings_contract, FILINGS_CONTRACT_ID),
        )


@dataclass(frozen=True, slots=True)
class Citation:
    company: str
    filing_type: str
    filing_date: date
    fiscal_period: str
    section_name: str
    excerpt: str
    source_uri: str
    chunk_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "company", _ensure_non_empty("company", self.company))
        object.__setattr__(self, "filing_type", _ensure_non_empty("filing_type", self.filing_type))
        object.__setattr__(
            self,
            "fiscal_period",
            _ensure_non_empty("fiscal_period", self.fiscal_period),
        )
        object.__setattr__(
            self,
            "section_name",
            _ensure_non_empty("section_name", self.section_name),
        )
        object.__setattr__(self, "excerpt", _ensure_non_empty("excerpt", self.excerpt))
        object.__setattr__(self, "source_uri", _ensure_non_empty("source_uri", self.source_uri))
        object.__setattr__(self, "chunk_id", _ensure_non_empty("chunk_id", self.chunk_id))


@dataclass(frozen=True, slots=True)
class SqlEvidence:
    query_id: str
    sql: str
    columns: tuple[str, ...]
    rows: tuple[dict[str, ScalarValue], ...]
    units: dict[str, str]
    statement_basis: str
    metric_name: str

    def __post_init__(self) -> None:
        normalized_columns = tuple(_ensure_non_empty("columns", column) for column in self.columns)
        if not normalized_columns:
            raise ValueError("columns must include at least one result column.")

        normalized_rows = tuple(dict(row) for row in self.rows)
        for row in normalized_rows:
            if set(row) != set(normalized_columns):
                raise ValueError("rows must contain the same keys declared in columns.")

        object.__setattr__(self, "query_id", _ensure_non_empty("query_id", self.query_id))
        object.__setattr__(self, "sql", _ensure_non_empty("sql", self.sql))
        object.__setattr__(self, "columns", normalized_columns)
        object.__setattr__(self, "rows", normalized_rows)
        object.__setattr__(self, "units", dict(self.units))
        object.__setattr__(
            self,
            "statement_basis",
            _ensure_non_empty("statement_basis", self.statement_basis),
        )
        object.__setattr__(self, "metric_name", _ensure_non_empty("metric_name", self.metric_name))


@dataclass(frozen=True, slots=True)
class ClaimGrounding:
    citations: tuple[Citation, ...] = ()
    sql_evidence: tuple[SqlEvidence, ...] = ()

    def __post_init__(self) -> None:
        if not self.citations and not self.sql_evidence:
            raise ValueError("grounding requires at least one citation or sql_evidence entry.")


@dataclass(frozen=True, slots=True)
class AnswerClaim:
    text: str
    claim_type: str
    grounding: ClaimGrounding

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _ensure_non_empty("text", self.text))
        object.__setattr__(
            self,
            "claim_type",
            ensure_allowed("claim_type", self.claim_type, ALLOWED_CLAIM_TYPES),
        )


@dataclass(frozen=True, slots=True)
class AnswerSection:
    title: str
    body: str
    claims: tuple[AnswerClaim, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "title", _ensure_non_empty("title", self.title))
        object.__setattr__(self, "body", _ensure_non_empty("body", self.body))


@dataclass(frozen=True, slots=True)
class ClarificationPayload:
    prompt: str
    missing_fields: tuple[str, ...]
    options: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        normalized_missing_fields = tuple(
            _ensure_non_empty("missing_fields", field_name) for field_name in self.missing_fields
        )
        if not normalized_missing_fields:
            raise ValueError("missing_fields must identify at least one ambiguous input.")

        object.__setattr__(self, "prompt", _ensure_non_empty("prompt", self.prompt))
        object.__setattr__(self, "missing_fields", normalized_missing_fields)
        object.__setattr__(
            self,
            "options",
            tuple(_ensure_non_empty("options", option) for option in self.options),
        )


@dataclass(frozen=True, slots=True)
class AuditPayload:
    route: str
    finance_contract: str = FINANCE_CONTRACT_ID
    filings_contract: str = FILINGS_CONTRACT_ID
    debug_enabled: bool = False
    sql_evidence: tuple[SqlEvidence, ...] = ()
    citation_ids: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "route", ensure_allowed("route", self.route, ALLOWED_ROUTES))
        object.__setattr__(
            self,
            "finance_contract",
            ensure_contract("finance_contract", self.finance_contract, FINANCE_CONTRACT_ID),
        )
        object.__setattr__(
            self,
            "filings_contract",
            ensure_contract("filings_contract", self.filings_contract, FILINGS_CONTRACT_ID),
        )
        object.__setattr__(
            self,
            "citation_ids",
            tuple(
                _ensure_non_empty("citation_ids", citation_id)
                for citation_id in self.citation_ids
            ),
        )
        object.__setattr__(
            self,
            "warnings",
            tuple(_ensure_non_empty("warnings", warning) for warning in self.warnings),
        )


@dataclass(frozen=True, slots=True)
class SeriesPoint:
    label: str
    value: NumericValue

    def __post_init__(self) -> None:
        object.__setattr__(self, "label", _ensure_non_empty("label", self.label))
        _ensure_numeric_value("value", self.value)


@dataclass(frozen=True, slots=True)
class LineChartSeries:
    name: str
    points: tuple[SeriesPoint, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _ensure_non_empty("name", self.name))
        if not self.points:
            raise ValueError("points must include at least one data point.")


@dataclass(frozen=True, slots=True)
class BarChartSeries:
    name: str
    values: tuple[SeriesPoint, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _ensure_non_empty("name", self.name))
        if not self.values:
            raise ValueError("values must include at least one bar.")


@dataclass(frozen=True, slots=True)
class TableColumn:
    key: str
    label: str
    unit: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _ensure_non_empty("key", self.key))
        object.__setattr__(self, "label", _ensure_non_empty("label", self.label))
        object.__setattr__(self, "unit", _ensure_optional_non_empty("unit", self.unit))


@dataclass(frozen=True, slots=True)
class KpiCardPayload:
    title: str
    sql_query_id: str
    metric: str
    value: NumericValue
    unit: str
    period_label: str
    kind: str = field(init=False, default="kpi_card")

    def __post_init__(self) -> None:
        object.__setattr__(self, "title", _ensure_non_empty("title", self.title))
        object.__setattr__(
            self,
            "sql_query_id",
            _ensure_non_empty("sql_query_id", self.sql_query_id),
        )
        object.__setattr__(self, "metric", _ensure_non_empty("metric", self.metric))
        _ensure_numeric_value("value", self.value)
        object.__setattr__(self, "unit", _ensure_non_empty("unit", self.unit))
        object.__setattr__(
            self,
            "period_label",
            _ensure_non_empty("period_label", self.period_label),
        )


@dataclass(frozen=True, slots=True)
class TablePayload:
    title: str
    sql_query_id: str
    columns: tuple[TableColumn, ...]
    rows: tuple[dict[str, ScalarValue], ...]
    kind: str = field(init=False, default="table")

    def __post_init__(self) -> None:
        object.__setattr__(self, "title", _ensure_non_empty("title", self.title))
        object.__setattr__(
            self,
            "sql_query_id",
            _ensure_non_empty("sql_query_id", self.sql_query_id),
        )
        if not self.columns:
            raise ValueError("columns must include at least one table column.")

        column_keys = tuple(column.key for column in self.columns)
        normalized_rows = tuple(dict(row) for row in self.rows)
        for row in normalized_rows:
            if set(row) != set(column_keys):
                raise ValueError("rows must contain the same keys declared by columns.")

        object.__setattr__(self, "rows", normalized_rows)


@dataclass(frozen=True, slots=True)
class LineChartPayload:
    title: str
    sql_query_id: str
    x_axis: str
    y_axis: str
    unit: str
    series: tuple[LineChartSeries, ...]
    kind: str = field(init=False, default="line_chart")

    def __post_init__(self) -> None:
        object.__setattr__(self, "title", _ensure_non_empty("title", self.title))
        object.__setattr__(
            self,
            "sql_query_id",
            _ensure_non_empty("sql_query_id", self.sql_query_id),
        )
        object.__setattr__(self, "x_axis", _ensure_non_empty("x_axis", self.x_axis))
        object.__setattr__(self, "y_axis", _ensure_non_empty("y_axis", self.y_axis))
        object.__setattr__(self, "unit", _ensure_non_empty("unit", self.unit))
        if not self.series:
            raise ValueError("series must include at least one line.")


@dataclass(frozen=True, slots=True)
class BarChartPayload:
    title: str
    sql_query_id: str
    category_axis: str
    value_axis: str
    unit: str
    series: tuple[BarChartSeries, ...]
    kind: str = field(init=False, default="bar_chart")

    def __post_init__(self) -> None:
        object.__setattr__(self, "title", _ensure_non_empty("title", self.title))
        object.__setattr__(
            self,
            "sql_query_id",
            _ensure_non_empty("sql_query_id", self.sql_query_id),
        )
        object.__setattr__(
            self,
            "category_axis",
            _ensure_non_empty("category_axis", self.category_axis),
        )
        object.__setattr__(self, "value_axis", _ensure_non_empty("value_axis", self.value_axis))
        object.__setattr__(self, "unit", _ensure_non_empty("unit", self.unit))
        if not self.series:
            raise ValueError("series must include at least one bar series.")


A2UIPayload: TypeAlias = KpiCardPayload | TablePayload | LineChartPayload | BarChartPayload


@dataclass(frozen=True, slots=True)
class AgentResponse:
    status: str
    route: str
    sections: tuple[AnswerSection, ...] = ()
    ui_payloads: tuple[A2UIPayload, ...] = ()
    clarification: ClarificationPayload | None = None
    audit: AuditPayload | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", ensure_allowed("status", self.status, ALLOWED_STATUSES))
        object.__setattr__(self, "route", ensure_allowed("route", self.route, ALLOWED_ROUTES))

        status_requires_clarification = self.status == "clarification_required"
        route_requires_clarification = self.route == "clarification_required"

        if status_requires_clarification != route_requires_clarification:
            raise ValueError(
                "status and route must both be clarification_required for clarification responses."
            )

        if status_requires_clarification:
            if self.clarification is None:
                raise ValueError(
                    "clarification is required when status and route are clarification_required."
                )
        elif self.clarification is not None:
            raise ValueError(
                "clarification is only allowed when status and route are clarification_required."
            )


__all__ = [
    "A2UIPayload",
    "AgentRequest",
    "AgentResponse",
    "AnswerClaim",
    "AnswerSection",
    "AuditPayload",
    "BarChartPayload",
    "BarChartSeries",
    "Citation",
    "ClaimGrounding",
    "ClarificationPayload",
    "KpiCardPayload",
    "LineChartPayload",
    "LineChartSeries",
    "ScalarValue",
    "SeriesPoint",
    "SqlEvidence",
    "TableColumn",
    "TablePayload",
]
