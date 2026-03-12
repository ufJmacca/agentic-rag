from __future__ import annotations

import unittest
from uuid import uuid4


class RootAgentSmokeTests(unittest.TestCase):
    def test_root_agent_executes_fixture_request_with_default_memory_session(self) -> None:
        # Arrange
        from google.adk.agents import BaseAgent

        from financial_agentic_rag.agent import root_agent
        from financial_agentic_rag.models import AgentRequest

        session_id = f"smoke-{uuid4().hex}"
        request = AgentRequest(
            question="Show Amazon operating income by segment.",
            session_id=session_id,
        )

        # Act
        response = root_agent.invoke(request)

        # Assert
        self.assertEqual("financial_agentic_rag", root_agent.name)
        self.assertIsInstance(root_agent, BaseAgent)
        self.assertEqual("ok", response["status"])
        self.assertEqual("sql_only", response["route"])
        self.assertEqual("memory", response["audit"]["session"]["backend"])
        self.assertEqual(session_id, response["audit"]["session"]["session_id"])
        self.assertEqual(1, response["audit"]["session"]["turn_count"])


if __name__ == "__main__":
    unittest.main()
