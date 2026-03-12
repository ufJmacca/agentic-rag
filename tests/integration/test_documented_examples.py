from __future__ import annotations

import json
import unittest
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
LIVE_EXAMPLE_NAMES = (
    "sql_only",
    "vector_only",
    "hybrid",
    "clarification_required",
    "unsupported",
)


def _load_example(name: str) -> dict[str, object]:
    return json.loads((EXAMPLES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _normalize_runtime_fields(payload: dict[str, object]) -> dict[str, object]:
    normalized = json.loads(json.dumps(payload))
    audit = normalized.get("audit")
    if isinstance(audit, dict):
        timings = audit.get("timings_ms")
        if isinstance(timings, dict):
            audit["timings_ms"] = {key: 0.0 for key in timings}
    return normalized


class DocumentedExamplesIntegrationTests(unittest.TestCase):
    maxDiff = None

    def test_live_documented_examples_match_fixture_backed_agent_responses(self) -> None:
        from financial_agentic_rag.agent import RootAgent
        from financial_agentic_rag.models import AgentRequest

        for example_name in LIVE_EXAMPLE_NAMES:
            with self.subTest(example_name=example_name):
                # Arrange
                example = _load_example(example_name)
                request_payload = dict(example["request"])
                expected_response = _normalize_runtime_fields(dict(example["response"]))
                agent = RootAgent(
                    name="financial_agentic_rag",
                    description="documented example agent",
                )
                request = AgentRequest(**request_payload)

                # Act
                response = agent.invoke(request)
                normalized_response = _normalize_runtime_fields(response)

                # Assert
                self.assertEqual(expected_response, normalized_response)


if __name__ == "__main__":
    unittest.main()
