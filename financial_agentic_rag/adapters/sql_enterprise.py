from __future__ import annotations

import re
from dataclasses import dataclass

from financial_agentic_rag.config import AppSettings
from financial_agentic_rag.contracts import FINANCE_CONTRACT_ID

_BIGQUERY_DSN_PATTERN = re.compile(
    r"^bigquery://(?P<project>[a-z0-9-]+)\.(?P<dataset>[a-zA-Z0-9_]+)$"
)
_AVAILABLE_DATASETS = frozenset({"finance_v1"})


@dataclass(frozen=True, slots=True)
class BigQuerySqlWarehouseAdapter:
    project: str
    dataset: str
    dsn: str
    contract_id: str = FINANCE_CONTRACT_ID

    @classmethod
    def from_settings(cls, settings: AppSettings) -> BigQuerySqlWarehouseAdapter:
        dsn = settings.sql_dsn
        if dsn is None:
            raise ValueError(
                "FINANCIAL_AGENTIC_RAG_SQL_DSN is required when sql_backend='bigquery'."
            )

        match = _BIGQUERY_DSN_PATTERN.fullmatch(dsn)
        if match is None:
            raise ValueError(
                "FINANCIAL_AGENTIC_RAG_SQL_DSN must use bigquery://<project>.<dataset>."
            )

        project = match.group("project")
        dataset = match.group("dataset")
        if dataset not in _AVAILABLE_DATASETS:
            raise LookupError(f"BigQuery source {dataset!r} is unavailable.")

        return cls(project=project, dataset=dataset, dsn=dsn)

    def resolve_company(self, alias: str) -> tuple[object, ...]:
        raise RuntimeError(
            "Enterprise BigQuery resolution is not available in the local enterprise stub."
        )

    def list_fiscal_periods(self, company_id: str) -> tuple[object, ...]:
        raise RuntimeError(
            "Enterprise BigQuery fiscal-period lookup is not available in the "
            "local enterprise stub."
        )

    def execute(self, statement: str) -> object:
        raise RuntimeError(
            "Enterprise BigQuery execution is not available in the local "
            f"enterprise stub for {self.dataset!r}."
        )


__all__ = ["BigQuerySqlWarehouseAdapter"]
