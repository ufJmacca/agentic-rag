from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from financial_agentic_rag.contracts import AgentRoute


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allowed: bool
    reason: str
    route: AgentRoute | None = None
    message: str | None = None


class PolicyGuard:
    """Deterministic request guardrail checks for unsupported asks."""

    _TRADE_EXECUTION_PATTERNS = (
        re.compile(r"\b(buy|sell|short|cover)\s+\d+\s+(shares?|contracts?)\b"),
        re.compile(r"\b(place|execute|submit)\b.{0,20}\b(order|trade)\b"),
    )
    _DIRECT_ADVICE_PATTERNS = (
        re.compile(r"\bshould i\s+(buy|sell)\b"),
        re.compile(r"\bis it time to\s+(buy|sell)\b"),
        re.compile(r"\bwould you\s+(buy|sell)\b"),
    )
    _WRITE_INTENT_PATTERNS = (
        re.compile(r"\b(update|insert|delete|upsert|write|modify)\b"),
        re.compile(r"\b(create|drop|alter)\b.{0,20}\b(table|schema|index)\b"),
    )
    _REAL_TIME_PRICING_PATTERNS = (
        re.compile(r"\b(stock price|share price|price)\b.*\b(right now|real[ -]?time|live)\b"),
        re.compile(r"\bcurrent\b.*\b(stock price|share price|price)\b"),
    )
    _NON_APPROVED_SOURCE_PATTERN = re.compile(
        r"\b(bloomberg|factset|capital iq|capiq|refinitiv|yahoo finance)\b"
    )
    _COVERAGE_UNIVERSE_PATTERN = re.compile(r"\bmy coverage universe\b")

    def evaluate(
        self,
        question: str,
        *,
        company_scope: Sequence[str] = (),
    ) -> PolicyDecision:
        normalized_question = _normalize_text(question)

        if (
            self._COVERAGE_UNIVERSE_PATTERN.search(normalized_question) is not None
            and not company_scope
        ):
            return PolicyDecision(
                allowed=False,
                route="unsupported",
                reason="policy_missing_company_scope_for_coverage_universe",
                message="Coverage-universe requests require an explicit company_scope.",
            )

        if _matches_any(normalized_question, self._TRADE_EXECUTION_PATTERNS):
            return PolicyDecision(
                allowed=False,
                route="unsupported",
                reason="policy_trade_execution",
                message="Trade execution is outside the approved agent scope.",
            )

        if _matches_any(normalized_question, self._DIRECT_ADVICE_PATTERNS):
            return PolicyDecision(
                allowed=False,
                route="unsupported",
                reason="policy_direct_investment_advice",
                message="Direct buy or sell advice is not supported.",
            )

        if _matches_any(normalized_question, self._WRITE_INTENT_PATTERNS):
            return PolicyDecision(
                allowed=False,
                route="unsupported",
                reason="policy_write_intent",
                message="The agent only supports read-only workflows.",
            )

        if _matches_any(normalized_question, self._REAL_TIME_PRICING_PATTERNS):
            return PolicyDecision(
                allowed=False,
                route="unsupported",
                reason="policy_real_time_pricing",
                message="Real-time pricing is outside the approved data sources.",
            )

        if self._NON_APPROVED_SOURCE_PATTERN.search(normalized_question) is not None:
            return PolicyDecision(
                allowed=False,
                route="unsupported",
                reason="policy_non_approved_data_source",
                message="Only the approved SQL warehouse and filing index are supported.",
            )

        return PolicyDecision(allowed=True, reason="allowed")


def _matches_any(value: str, patterns: Sequence[re.Pattern[str]]) -> bool:
    return any(pattern.search(value) is not None for pattern in patterns)


def _normalize_text(value: str) -> str:
    return " ".join(value.lower().split())


__all__ = ["PolicyDecision", "PolicyGuard"]
