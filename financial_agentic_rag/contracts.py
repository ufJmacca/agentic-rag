from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, TypeAlias

AgentStatus: TypeAlias = Literal[
    "ok",
    "partial",
    "clarification_required",
    "unsupported",
    "failed",
]
AgentRoute: TypeAlias = Literal[
    "vector_only",
    "sql_only",
    "hybrid",
    "clarification_required",
    "unsupported",
]
AnswerClaimType: TypeAlias = Literal["reported", "derived", "interpretation"]
AuditMode: TypeAlias = Literal["off", "summary", "full"]
SqlBackend: TypeAlias = Literal["mock", "bigquery"]
VectorBackend: TypeAlias = Literal["mock", "vertex_ai_vector_search"]
SessionBackend: TypeAlias = Literal["memory", "vertex_session"]

ALLOWED_STATUSES = frozenset({"ok", "partial", "clarification_required", "unsupported", "failed"})
ALLOWED_ROUTES = frozenset(
    {"vector_only", "sql_only", "hybrid", "clarification_required", "unsupported"}
)
ALLOWED_CLAIM_TYPES = frozenset({"reported", "derived", "interpretation"})
ALLOWED_AUDIT_MODES = frozenset({"off", "summary", "full"})
ALLOWED_SQL_BACKENDS = frozenset({"mock", "bigquery"})
ALLOWED_VECTOR_BACKENDS = frozenset({"mock", "vertex_ai_vector_search"})
ALLOWED_SESSION_BACKENDS = frozenset({"memory", "vertex_session"})

FINANCE_CONTRACT_ID = "finance_v1"
FILINGS_CONTRACT_ID = "filings_v1"


@dataclass(frozen=True, slots=True)
class LogicalContract:
    """Stable logical interface that later slices implement against."""

    contract_id: str
    description: str
    required_fields: tuple[str, ...]


FINANCE_CONTRACT = LogicalContract(
    contract_id=FINANCE_CONTRACT_ID,
    description=(
        "Structured SQL result contract for financial statement facts, period labels, units, "
        "and derived metric provenance."
    ),
    required_fields=(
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
    ),
)

FILINGS_CONTRACT = LogicalContract(
    contract_id=FILINGS_CONTRACT_ID,
    description=(
        "Vector retrieval contract for filing excerpts and citation-ready metadata used in "
        "narrative answers."
    ),
    required_fields=(
        "company",
        "filing_type",
        "filing_date",
        "fiscal_period",
        "section_name",
        "source_uri",
        "chunk_id",
        "excerpt",
    ),
)


def ensure_allowed(field_name: str, value: str, allowed_values: Collection[str]) -> str:
    if value not in allowed_values:
        allowed = ", ".join(sorted(allowed_values))
        raise ValueError(f"{field_name} must be one of {allowed}; got {value!r}.")
    return value


def ensure_contract(field_name: str, value: str, expected_contract_id: str) -> str:
    if value != expected_contract_id:
        raise ValueError(
            f"{field_name} must be pinned to {expected_contract_id!r}; got {value!r}."
        )
    return value


__all__ = [
    "ALLOWED_AUDIT_MODES",
    "ALLOWED_CLAIM_TYPES",
    "ALLOWED_ROUTES",
    "ALLOWED_SESSION_BACKENDS",
    "ALLOWED_SQL_BACKENDS",
    "ALLOWED_STATUSES",
    "ALLOWED_VECTOR_BACKENDS",
    "AgentRoute",
    "AgentStatus",
    "AnswerClaimType",
    "AuditMode",
    "FILINGS_CONTRACT",
    "FILINGS_CONTRACT_ID",
    "FINANCE_CONTRACT",
    "FINANCE_CONTRACT_ID",
    "LogicalContract",
    "SessionBackend",
    "SqlBackend",
    "VectorBackend",
    "ensure_allowed",
    "ensure_contract",
]
