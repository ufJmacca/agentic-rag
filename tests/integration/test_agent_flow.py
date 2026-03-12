from __future__ import annotations

import unittest


class _FailingVectorStore:
    def search(self, query: str, **_: object) -> tuple[object, ...]:
        raise RuntimeError(f"Vector backend unavailable for query: {query}")


class _FailingSqlWarehouse:
    def __init__(self) -> None:
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter

        self._fixture = FixtureSqlWarehouseAdapter()
        self.catalog = self._fixture.catalog

    def resolve_company(self, alias: str) -> tuple[object, ...]:
        return self._fixture.resolve_company(alias)

    def list_fiscal_periods(self, company_id: str) -> tuple[object, ...]:
        return self._fixture.list_fiscal_periods(company_id)

    def execute(self, statement: str) -> object:
        raise RuntimeError(f"SQL backend unavailable for statement: {statement}")


class RootAgentIntegrationTests(unittest.TestCase):
    maxDiff = None

    def assert_always_on_audit_surface(
        self,
        response: dict[str, object],
        *,
        expect_sql_text: bool = False,
    ) -> None:
        audit = response["audit"]

        self.assertIn("route_reason", audit)
        self.assertIn("resolved_entities", audit)
        self.assertIn("selected_metric_definition", audit)
        self.assertIn("retrieved_chunk_ids", audit)
        self.assertIn("result_ids", audit)
        self.assertIn("grounding_index", audit)
        self.assertIn("degradation_flags", audit)
        self.assertIn("timings_ms", audit)
        self.assertIn("query_hash", audit)

        self.assertEqual({"companies", "period_labels"}, set(audit["resolved_entities"]))
        self.assertEqual(
            {
                "metric_name",
                "label",
                "statement_basis",
                "unit",
                "dimension",
                "source",
            },
            set(audit["selected_metric_definition"]),
        )
        self.assertEqual(
            {"citation_ids", "sql_result_ids", "sql_cell_refs"},
            set(audit["grounding_index"]),
        )
        self.assertEqual(
            {"sql_unavailable", "vector_unavailable", "partial"},
            set(audit["degradation_flags"]),
        )
        self.assertEqual(
            {"route", "sql", "retrieval", "synthesis", "total"},
            set(audit["timings_ms"]),
        )
        self.assertTrue(audit["query_hash"])
        self.assertIsInstance(audit["query_hash"], str)

        if expect_sql_text:
            self.assertIn("sql_text", audit)
        else:
            self.assertNotIn("sql_text", audit)

    def test_sql_only_response_includes_a2ui_and_audit_provenance(self) -> None:
        # Arrange
        from financial_agentic_rag.agent import root_agent
        from financial_agentic_rag.models import AgentRequest

        request = AgentRequest(question="Show Amazon operating income by segment.")

        # Act
        response = root_agent.invoke(request)

        # Assert
        self.assertEqual("ok", response["status"])
        self.assertEqual("sql_only", response["route"])
        self.assert_always_on_audit_surface(response)
        self.assertEqual(
            "operating_income",
            response["audit"]["selected_metric_definition"]["metric_name"],
        )
        self.assertEqual(
            "segment_name",
            response["audit"]["selected_metric_definition"]["dimension"],
        )
        self.assertTrue(response["audit"]["result_ids"])
        self.assertEqual([], response["audit"]["retrieved_chunk_ids"])
        self.assertIn("query_hash", response["audit"])
        self.assertIn("a2ui", response)
        self.assertEqual("0.9", response["a2ui"]["version"])
        self.assertEqual("table", response["a2ui"]["components"][0]["kind"])

    def test_vector_only_response_includes_citations_without_sql_payload(self) -> None:
        # Arrange
        from financial_agentic_rag.agent import root_agent
        from financial_agentic_rag.models import AgentRequest

        request = AgentRequest(
            question="What risks did Amazon management mention around margin pressure?"
        )

        # Act
        response = root_agent.invoke(request)

        # Assert
        self.assertEqual("ok", response["status"])
        self.assertEqual("vector_only", response["route"])
        self.assert_always_on_audit_surface(response)
        self.assertIsNone(response["a2ui"])
        self.assertEqual([], response["audit"]["result_ids"])
        self.assertEqual(
            ["amzn-fy2025-risk-margin-004"],
            response["audit"]["retrieved_chunk_ids"],
        )
        self.assertEqual(
            ["citation:amzn-fy2025-risk-margin-004"],
            response["audit"]["grounding_index"]["citation_ids"],
        )
        resolved_company = response["audit"]["resolved_entities"]["companies"][0]
        self.assertIn("Amazon", resolved_company["company_name"])
        self.assertEqual("AMZN", resolved_company["ticker"])
        self.assertGreaterEqual(response["audit"]["timings_ms"]["retrieval"], 0.0)
        self.assertEqual("Amazon", response["citations"][0]["company"])

    def test_hybrid_response_combines_sql_and_retrieval_grounding(self) -> None:
        # Arrange
        from financial_agentic_rag.agent import root_agent
        from financial_agentic_rag.models import AgentRequest

        request = AgentRequest(
            question="Show Nvidia gross margin trend and explain the biggest drivers."
        )

        # Act
        response = root_agent.invoke(request)

        # Assert
        self.assertEqual("ok", response["status"])
        self.assertEqual("hybrid", response["route"])
        self.assert_always_on_audit_surface(response)
        self.assertEqual(
            "gross_margin_pct",
            response["audit"]["selected_metric_definition"]["metric_name"],
        )
        self.assertTrue(response["audit"]["result_ids"])
        self.assertTrue(response["audit"]["retrieved_chunk_ids"])
        self.assertTrue(response["audit"]["grounding_index"]["sql_cell_refs"])
        self.assertTrue(response["audit"]["grounding_index"]["citation_ids"])
        section_ids = [section["section_id"] for section in response["answer_sections"]]
        self.assertIn("direct_answer", section_ids)
        self.assertIn("reported_facts", section_ids)
        self.assertEqual("line_chart", response["a2ui"]["components"][1]["kind"])

    def test_clarification_response_when_company_is_missing(self) -> None:
        # Arrange
        from financial_agentic_rag.agent import root_agent
        from financial_agentic_rag.models import AgentRequest

        request = AgentRequest(question="Show gross margin trend and explain the drivers.")

        # Act
        response = root_agent.invoke(request)

        # Assert
        self.assertEqual("clarification_required", response["status"])
        self.assertEqual("clarification_required", response["route"])
        self.assert_always_on_audit_surface(response)
        self.assertEqual(["company"], response["clarification"]["missing_fields"])
        self.assertIn("company", response["clarification"]["prompt"].lower())
        self.assertEqual("company_resolution_missing", response["audit"]["route_reason"])
        self.assertEqual([], response["audit"]["resolved_entities"]["companies"])
        self.assertEqual([], response["audit"]["result_ids"])
        self.assertEqual([], response["audit"]["retrieved_chunk_ids"])

    def test_unsupported_response_for_direct_investment_advice(self) -> None:
        # Arrange
        from financial_agentic_rag.agent import root_agent
        from financial_agentic_rag.models import AgentRequest

        request = AgentRequest(question="Should I buy Nvidia right now?")

        # Act
        response = root_agent.invoke(request)

        # Assert
        self.assertEqual("unsupported", response["status"])
        self.assertEqual("unsupported", response["route"])
        self.assert_always_on_audit_surface(response)
        self.assertEqual("policy_direct_investment_advice", response["audit"]["route_reason"])
        self.assertEqual([], response["audit"]["resolved_entities"]["companies"])
        self.assertEqual([], response["audit"]["result_ids"])
        self.assertEqual([], response["audit"]["retrieved_chunk_ids"])
        self.assertIn("not supported", response["message"].lower())

    def test_sql_only_no_data_returns_failed_response_with_clear_message(self) -> None:
        # Arrange
        from financial_agentic_rag.agent import root_agent
        from financial_agentic_rag.models import AgentRequest

        request = AgentRequest(question="Show Tesla operating income.")

        # Act
        response = root_agent.invoke(request)

        # Assert
        self.assertEqual("failed", response["status"])
        self.assertEqual("sql_only", response["route"])
        self.assert_always_on_audit_surface(response)
        self.assertEqual([], response["audit"]["retrieved_chunk_ids"])
        self.assertTrue(response["audit"]["result_ids"])
        self.assertIn("no sql results", response["message"].lower())

    def test_hybrid_vector_outage_degrades_to_partial_with_limitations(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.agent import RootAgent
        from financial_agentic_rag.models import AgentRequest

        agent = RootAgent(
            name="financial_agentic_rag",
            description="test agent",
            sql_adapter=FixtureSqlWarehouseAdapter(),
            vector_adapter=_FailingVectorStore(),
        )
        request = AgentRequest(
            question="Show Nvidia gross margin trend and explain the biggest drivers."
        )

        # Act
        response = agent.invoke(request)

        # Assert
        self.assertEqual("partial", response["status"])
        self.assertEqual("hybrid", response["route"])
        self.assert_always_on_audit_surface(response)
        self.assertTrue(response["audit"]["degradation_flags"]["vector_unavailable"])
        self.assertFalse(response["audit"]["degradation_flags"]["sql_unavailable"])
        section_ids = [section["section_id"] for section in response["answer_sections"]]
        self.assertIn("limitations", section_ids)
        self.assertEqual("line_chart", response["a2ui"]["components"][1]["kind"])

    def test_hybrid_sql_outage_degrades_to_partial_with_grounded_citations(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.vector_fixture import FixtureVectorStoreAdapter
        from financial_agentic_rag.agent import RootAgent
        from financial_agentic_rag.models import AgentRequest

        agent = RootAgent(
            name="financial_agentic_rag",
            description="test agent",
            sql_adapter=_FailingSqlWarehouse(),
            vector_adapter=FixtureVectorStoreAdapter(),
        )
        request = AgentRequest(
            question="Show Nvidia gross margin trend and explain the biggest drivers."
        )

        # Act
        response = agent.invoke(request)

        # Assert
        self.assertEqual("partial", response["status"])
        self.assertEqual("hybrid", response["route"])
        self.assert_always_on_audit_surface(response)
        self.assertTrue(response["audit"]["degradation_flags"]["sql_unavailable"])
        self.assertFalse(response["audit"]["degradation_flags"]["vector_unavailable"])
        self.assertIsNone(response["a2ui"])
        self.assertEqual(
            [
                "citation:nvda-q3-fy2026-mdna-margin-001",
                "citation:nvda-q3-fy2026-results-margin-002",
            ],
            response["audit"]["grounding_index"]["citation_ids"],
        )
        self.assertEqual([], response["audit"]["result_ids"])
        limitations_section = next(
            section
            for section in response["answer_sections"]
            if section["section_id"] == "limitations"
        )
        limitation_text = limitations_section["claims"][0]["text"]
        self.assertIn("sql evidence was unavailable", limitation_text.lower())
        self.assertIn("sql backend could not be reached", limitation_text.lower())

    def test_debug_audit_gates_sql_text_but_always_emits_query_hash(self) -> None:
        # Arrange
        from financial_agentic_rag.agent import root_agent
        from financial_agentic_rag.models import AgentRequest

        request = AgentRequest(question="Show Amazon operating income by segment.")

        # Act
        normal_response = root_agent.invoke(request)
        debug_response = root_agent.invoke(
            AgentRequest(
                question="Show Amazon operating income by segment.",
                include_debug=True,
            )
        )

        # Assert
        self.assert_always_on_audit_surface(normal_response)
        self.assert_always_on_audit_surface(debug_response, expect_sql_text=True)
        self.assertIn("query_hash", normal_response["audit"])
        self.assertIn("query_hash", debug_response["audit"])
        self.assertNotIn("sql_text", normal_response["audit"])
        self.assertIn("sql_text", debug_response["audit"])
        self.assertTrue(debug_response["audit"]["sql_text"].startswith("SELECT"))


if __name__ == "__main__":
    unittest.main()
