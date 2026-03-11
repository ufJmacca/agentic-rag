from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
from financial_agentic_rag.contracts import AgentRoute
from financial_agentic_rag.policy import PolicyGuard
from financial_agentic_rag.resolution.entities import resolve_companies
from financial_agentic_rag.resolution.periods import resolve_periods


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    route: AgentRoute
    reason: str
    company_ids: tuple[str, ...] = ()
    period_labels: tuple[str, ...] = ()
    options: tuple[str, ...] = ()
    message: str | None = None


class RequestRouter:
    def __init__(
        self,
        *,
        warehouse: FixtureSqlWarehouseAdapter | None = None,
        policy_guard: PolicyGuard | None = None,
    ) -> None:
        self._warehouse = warehouse or FixtureSqlWarehouseAdapter()
        self._policy_guard = policy_guard or PolicyGuard()

    def route(
        self,
        question: str,
        *,
        company_scope: Sequence[str] = (),
    ) -> RoutingDecision:
        policy_decision = self._policy_guard.evaluate(question, company_scope=company_scope)
        if not policy_decision.allowed:
            return RoutingDecision(
                route="unsupported",
                reason=policy_decision.reason,
                message=policy_decision.message,
            )

        company_resolution = resolve_companies(
            question,
            warehouse=self._warehouse,
            company_scope=company_scope,
        )
        if company_resolution.status != "ok":
            return RoutingDecision(
                route="clarification_required",
                reason=company_resolution.reason,
                company_ids=tuple(company.company_id for company in company_resolution.companies),
                options=company_resolution.options,
                message=company_resolution.message,
            )

        period_resolution = resolve_periods(
            question,
            companies=company_resolution.companies,
            warehouse=self._warehouse,
        )
        if period_resolution.status != "ok":
            return RoutingDecision(
                route="clarification_required",
                reason=period_resolution.reason,
                company_ids=tuple(company.company_id for company in company_resolution.companies),
                period_labels=period_resolution.period_labels,
                message=period_resolution.message,
            )

        wants_narrative = _needs_narrative(question)
        wants_quantitative = _needs_quantitative(question, period_resolution.period_labels)

        if wants_narrative and wants_quantitative:
            route: AgentRoute = "hybrid"
            reason = "route_hybrid_narrative_and_quantitative"
        elif wants_narrative:
            route = "vector_only"
            reason = "route_vector_narrative_only"
        elif wants_quantitative:
            route = "sql_only"
            reason = "route_sql_structured_metric"
        else:
            route = "clarification_required"
            reason = "route_intent_unclear"

        return RoutingDecision(
            route=route,
            reason=reason,
            company_ids=tuple(company.company_id for company in company_resolution.companies),
            period_labels=period_resolution.period_labels,
        )


_NARRATIVE_PATTERNS = (
    re.compile(r"\b(explain|why|driver|drivers)\b"),
    re.compile(r"\b(risk|risks|risk factors)\b"),
    re.compile(r"\b(management|commentary|md&a|discussed|mention|mentioned|summarize)\b"),
)

_QUANTITATIVE_PATTERNS = (
    re.compile(r"\b(show|compare|trend|rank|ranking)\b"),
    re.compile(r"\b(growth|increase|decrease|improve|decline)\b"),
    re.compile(r"\b(gross margin|operating margin|free cash flow|operating cash flow)\b"),
    re.compile(r"\b(revenue|operating income|debt|inventory|cash flow)\b"),
    re.compile(r"\bgrow faster than\b"),
)


def _needs_narrative(question: str) -> bool:
    normalized_question = " ".join(question.lower().split())
    return any(pattern.search(normalized_question) is not None for pattern in _NARRATIVE_PATTERNS)


def _needs_quantitative(question: str, period_labels: tuple[str, ...]) -> bool:
    if period_labels:
        return True

    normalized_question = " ".join(question.lower().split())
    return any(
        pattern.search(normalized_question) is not None
        for pattern in _QUANTITATIVE_PATTERNS
    )


__all__ = ["RequestRouter", "RoutingDecision"]
