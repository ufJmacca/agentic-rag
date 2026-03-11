from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RootAgent:
    """Minimal bootstrap handle for the future ADK root agent."""

    name: str
    description: str


root_agent = RootAgent(
    name="financial_agentic_rag",
    description="Bootstrap root agent placeholder for the Financial Agentic RAG Analyst.",
)
