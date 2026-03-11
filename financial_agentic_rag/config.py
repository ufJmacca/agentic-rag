from __future__ import annotations

import os
from dataclasses import dataclass

from .contracts import (
    ALLOWED_AUDIT_MODES,
    ALLOWED_SESSION_BACKENDS,
    ALLOWED_SQL_BACKENDS,
    ALLOWED_VECTOR_BACKENDS,
    FILINGS_CONTRACT_ID,
    FINANCE_CONTRACT_ID,
    ensure_allowed,
    ensure_contract,
)


def _read_bool(env_var: str, default: bool) -> bool:
    raw_value = os.getenv(env_var)
    if raw_value is None or raw_value == "":
        return default

    normalized_value = raw_value.strip().lower()
    if normalized_value in {"1", "true", "yes", "on"}:
        return True
    if normalized_value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{env_var} must be a boolean string; got {raw_value!r}.")


def _read_int(env_var: str, default: int) -> int:
    raw_value = os.getenv(env_var)
    if raw_value is None or raw_value == "":
        return default

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{env_var} must be an integer; got {raw_value!r}.") from exc

    if value <= 0:
        raise ValueError(f"{env_var} must be greater than zero; got {value!r}.")
    return value


def _read_optional_string(env_var: str) -> str | None:
    raw_value = os.getenv(env_var)
    if raw_value is None:
        return None

    normalized_value = raw_value.strip()
    return normalized_value or None


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Runtime settings for backend selection and stable logical-contract pins."""

    sql_backend: str = "mock"
    vector_backend: str = "mock"
    session_backend: str = "memory"
    default_row_limit: int = 50
    max_row_limit: int = 200
    retrieval_top_k: int = 8
    retrieval_max_excerpts: int = 12
    audit_mode: str = "summary"
    debug: bool = False
    finance_contract: str = FINANCE_CONTRACT_ID
    filings_contract: str = FILINGS_CONTRACT_ID
    sql_dsn: str | None = None
    vector_index: str | None = None
    google_cloud_project: str | None = None
    google_cloud_location: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "sql_backend",
            ensure_allowed("sql_backend", self.sql_backend, ALLOWED_SQL_BACKENDS),
        )
        object.__setattr__(
            self,
            "vector_backend",
            ensure_allowed("vector_backend", self.vector_backend, ALLOWED_VECTOR_BACKENDS),
        )
        object.__setattr__(
            self,
            "session_backend",
            ensure_allowed("session_backend", self.session_backend, ALLOWED_SESSION_BACKENDS),
        )
        object.__setattr__(
            self,
            "audit_mode",
            ensure_allowed("audit_mode", self.audit_mode, ALLOWED_AUDIT_MODES),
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

        if self.default_row_limit > self.max_row_limit:
            raise ValueError("default_row_limit must be less than or equal to max_row_limit.")
        if self.retrieval_top_k > self.retrieval_max_excerpts:
            raise ValueError(
                "retrieval_top_k must be less than or equal to retrieval_max_excerpts."
            )

    @classmethod
    def from_env(cls) -> AppSettings:
        return cls(
            sql_backend=_read_optional_string("FINANCIAL_AGENTIC_RAG_SQL_BACKEND") or "mock",
            vector_backend=(
                _read_optional_string("FINANCIAL_AGENTIC_RAG_VECTOR_BACKEND") or "mock"
            ),
            session_backend=(
                _read_optional_string("FINANCIAL_AGENTIC_RAG_SESSION_BACKEND") or "memory"
            ),
            default_row_limit=_read_int("FINANCIAL_AGENTIC_RAG_DEFAULT_ROW_LIMIT", 50),
            max_row_limit=_read_int("FINANCIAL_AGENTIC_RAG_MAX_ROW_LIMIT", 200),
            retrieval_top_k=_read_int("FINANCIAL_AGENTIC_RAG_RETRIEVAL_TOP_K", 8),
            retrieval_max_excerpts=_read_int(
                "FINANCIAL_AGENTIC_RAG_RETRIEVAL_MAX_EXCERPTS",
                12,
            ),
            audit_mode=_read_optional_string("FINANCIAL_AGENTIC_RAG_AUDIT_MODE") or "summary",
            debug=_read_bool("FINANCIAL_AGENTIC_RAG_DEBUG", False),
            finance_contract=(
                _read_optional_string("FINANCIAL_AGENTIC_RAG_FINANCE_CONTRACT")
                or FINANCE_CONTRACT_ID
            ),
            filings_contract=(
                _read_optional_string("FINANCIAL_AGENTIC_RAG_FILINGS_CONTRACT")
                or FILINGS_CONTRACT_ID
            ),
            sql_dsn=_read_optional_string("FINANCIAL_AGENTIC_RAG_SQL_DSN"),
            vector_index=_read_optional_string("FINANCIAL_AGENTIC_RAG_VECTOR_INDEX"),
            google_cloud_project=_read_optional_string(
                "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_PROJECT"
            ),
            google_cloud_location=_read_optional_string(
                "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_LOCATION"
            ),
        )


__all__ = ["AppSettings"]
