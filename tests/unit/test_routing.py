from __future__ import annotations

import unittest


class RequestRouterTests(unittest.TestCase):
    def test_routes_narrative_only_questions_to_vector_only(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.routing import RequestRouter

        router = RequestRouter(warehouse=FixtureSqlWarehouseAdapter())

        # Act
        decision = router.route("What risks did NVIDIA management mention around margin pressure?")

        # Assert
        self.assertEqual("vector_only", decision.route)
        self.assertEqual("route_vector_narrative_only", decision.reason)
        self.assertEqual(("nvda",), decision.company_ids)
        self.assertEqual((), decision.period_labels)

    def test_routes_structured_metric_questions_to_sql_only(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.routing import RequestRouter

        router = RequestRouter(warehouse=FixtureSqlWarehouseAdapter())

        # Act
        decision = router.route("Show NVDA gross margin over the last four quarters.")

        # Assert
        self.assertEqual("sql_only", decision.route)
        self.assertEqual("route_sql_structured_metric", decision.reason)
        self.assertEqual(("nvda",), decision.company_ids)
        self.assertEqual(
            ("Q4 FY2025", "Q3 FY2025", "Q2 FY2025", "Q1 FY2025"),
            decision.period_labels,
        )

    def test_routes_questions_needing_numeric_and_narrative_evidence_to_hybrid(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.routing import RequestRouter

        router = RequestRouter(warehouse=FixtureSqlWarehouseAdapter())

        # Act
        decision = router.route(
            "Show NVDA gross margin over the last four quarters and explain the drivers "
            "management discussed."
        )

        # Assert
        self.assertEqual("hybrid", decision.route)
        self.assertEqual("route_hybrid_narrative_and_quantitative", decision.reason)
        self.assertEqual(("nvda",), decision.company_ids)
        self.assertEqual(4, len(decision.period_labels))

    def test_routes_ambiguous_company_requests_to_clarification_required(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.routing import RequestRouter

        router = RequestRouter(warehouse=FixtureSqlWarehouseAdapter())

        # Act
        decision = router.route("Show delta revenue growth over the last four quarters.")

        # Assert
        self.assertEqual("clarification_required", decision.route)
        self.assertEqual("company_resolution_ambiguous", decision.reason)
        self.assertEqual(("DAL", "DLA"), decision.options)

    def test_routes_policy_violations_to_unsupported(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.routing import RequestRouter

        router = RequestRouter(warehouse=FixtureSqlWarehouseAdapter())

        # Act
        decision = router.route("Should I buy NVIDIA right now?")

        # Assert
        self.assertEqual("unsupported", decision.route)
        self.assertEqual("policy_direct_investment_advice", decision.reason)

    def test_routes_multi_company_relative_period_requests_to_clarification_required(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.routing import RequestRouter

        router = RequestRouter(warehouse=FixtureSqlWarehouseAdapter())

        # Act
        decision = router.route(
            "Compare gross margin over the last year.",
            company_scope=("NVDA", "AMZN"),
        )

        # Assert
        self.assertEqual("clarification_required", decision.route)
        self.assertEqual("period_requires_comparable_basis", decision.reason)
        self.assertEqual(("nvda", "amzn"), decision.company_ids)

    def test_routes_unavailable_relative_history_to_clarification_required(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.routing import RequestRouter

        router = RequestRouter(warehouse=FixtureSqlWarehouseAdapter())

        # Act
        decision = router.route("Show NVDA free cash flow for the last three fiscal years.")

        # Assert
        self.assertEqual("clarification_required", decision.route)
        self.assertEqual("period_history_insufficient", decision.reason)
        self.assertEqual(("nvda",), decision.company_ids)
        self.assertEqual((), decision.period_labels)
        self.assertEqual(
            "Requested 3 fiscal years for NVDA, but only 2 fiscal years are available "
            "in fiscal_period_dim.",
            decision.message,
        )

    def test_routes_scoped_coverage_universe_requests_normally(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.routing import RequestRouter

        router = RequestRouter(warehouse=FixtureSqlWarehouseAdapter())

        # Act
        decision = router.route(
            "Which companies in my coverage universe had the strongest free cash flow growth?",
            company_scope=("NVDA", "AMZN"),
        )

        # Assert
        self.assertEqual("sql_only", decision.route)
        self.assertEqual("route_sql_structured_metric", decision.reason)
        self.assertEqual(("nvda", "amzn"), decision.company_ids)
        self.assertEqual((), decision.period_labels)


if __name__ == "__main__":
    unittest.main()
