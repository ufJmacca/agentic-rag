from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from financial_agentic_rag.models import NumericValue

ALLOWED_RESTATEMENT_STATUSES = frozenset({"ok", "not_computable", "clarification_required"})


def _ensure_non_empty(field_name: str, value: str) -> str:
    normalized_value = value.strip()
    if not normalized_value:
        raise ValueError(f"{field_name} must not be blank.")
    return normalized_value


class RestatementFact(Protocol):
    @property
    def metric_name(self) -> str: ...

    @property
    def value(self) -> NumericValue: ...

    @property
    def unit(self) -> str: ...

    @property
    def scale(self) -> str: ...

    @property
    def is_restatement(self) -> bool | None: ...


RestatementFactT = TypeVar("RestatementFactT", bound=RestatementFact)


@dataclass(frozen=True, slots=True)
class RestatementResolution(Generic[RestatementFactT]):
    status: str
    rows: tuple[RestatementFactT, ...] = ()
    reason: str | None = None

    def __post_init__(self) -> None:
        normalized_status = _ensure_non_empty("status", self.status)
        if normalized_status not in ALLOWED_RESTATEMENT_STATUSES:
            allowed_statuses = ", ".join(sorted(ALLOWED_RESTATEMENT_STATUSES))
            raise ValueError(f"status must be one of {allowed_statuses}; got {self.status!r}.")
        object.__setattr__(self, "status", normalized_status)
        object.__setattr__(self, "rows", tuple(self.rows))
        object.__setattr__(self, "reason", None if self.reason is None else self.reason.strip())


def resolve_restatement_rows(
    rows: tuple[RestatementFactT, ...] | list[RestatementFactT],
) -> RestatementResolution[RestatementFactT]:
    row_tuple = tuple(rows)
    if not row_tuple:
        return RestatementResolution(
            status="not_computable",
            reason="No numeric facts were available for restatement resolution.",
        )

    restated_rows = tuple(row for row in row_tuple if row.is_restatement is True)
    if not restated_rows:
        return RestatementResolution(status="ok", rows=row_tuple)

    first_row = restated_rows[0]
    if any(not _rows_equivalent(first_row, candidate) for candidate in restated_rows[1:]):
        return RestatementResolution(
            status="clarification_required",
            reason=f"Conflicting restated values remain for {first_row.metric_name}.",
        )

    return RestatementResolution(status="ok", rows=(first_row,))


def _rows_equivalent(left: RestatementFact, right: RestatementFact) -> bool:
    return (
        left.metric_name == right.metric_name
        and left.value == right.value
        and left.unit == right.unit
        and left.scale == right.scale
    )


__all__ = ["RestatementResolution", "resolve_restatement_rows"]
