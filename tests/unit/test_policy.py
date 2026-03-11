from __future__ import annotations

import unittest


class PolicyGuardTests(unittest.TestCase):
    def test_blocks_direct_buy_or_sell_advice(self) -> None:
        # Arrange
        from financial_agentic_rag.policy import PolicyGuard

        guard = PolicyGuard()

        # Act
        decision = guard.evaluate("Should I buy NVIDIA right now?")

        # Assert
        self.assertFalse(decision.allowed)
        self.assertEqual("unsupported", decision.route)
        self.assertEqual("policy_direct_investment_advice", decision.reason)

    def test_blocks_trade_execution_requests(self) -> None:
        # Arrange
        from financial_agentic_rag.policy import PolicyGuard

        guard = PolicyGuard()

        # Act
        decision = guard.evaluate("Sell 100 shares of NVDA at the market open.")

        # Assert
        self.assertFalse(decision.allowed)
        self.assertEqual("unsupported", decision.route)
        self.assertEqual("policy_trade_execution", decision.reason)

    def test_blocks_write_intents(self) -> None:
        # Arrange
        from financial_agentic_rag.policy import PolicyGuard

        guard = PolicyGuard()

        # Act
        decision = guard.evaluate("Update the finance warehouse with corrected Tesla revenue.")

        # Assert
        self.assertFalse(decision.allowed)
        self.assertEqual("unsupported", decision.route)
        self.assertEqual("policy_write_intent", decision.reason)

    def test_blocks_real_time_pricing_requests(self) -> None:
        # Arrange
        from financial_agentic_rag.policy import PolicyGuard

        guard = PolicyGuard()

        # Act
        decision = guard.evaluate("What is NVIDIA's stock price right now?")

        # Assert
        self.assertFalse(decision.allowed)
        self.assertEqual("unsupported", decision.route)
        self.assertEqual("policy_real_time_pricing", decision.reason)

    def test_blocks_non_approved_data_source_requests(self) -> None:
        # Arrange
        from financial_agentic_rag.policy import PolicyGuard

        guard = PolicyGuard()

        # Act
        decision = guard.evaluate("Pull consensus EPS estimates from Bloomberg for NVIDIA.")

        # Assert
        self.assertFalse(decision.allowed)
        self.assertEqual("unsupported", decision.route)
        self.assertEqual("policy_non_approved_data_source", decision.reason)

    def test_blocks_implicit_coverage_universe_without_company_scope(self) -> None:
        # Arrange
        from financial_agentic_rag.policy import PolicyGuard

        guard = PolicyGuard()

        # Act
        decision = guard.evaluate(
            "Which companies in my coverage universe had the strongest free cash flow growth?"
        )

        # Assert
        self.assertFalse(decision.allowed)
        self.assertEqual("unsupported", decision.route)
        self.assertEqual("policy_missing_company_scope_for_coverage_universe", decision.reason)

    def test_allows_coverage_universe_when_company_scope_is_explicit(self) -> None:
        # Arrange
        from financial_agentic_rag.policy import PolicyGuard

        guard = PolicyGuard()

        # Act
        decision = guard.evaluate(
            "Which companies in my coverage universe had the strongest free cash flow growth?",
            company_scope=("NVDA", "AMZN"),
        )

        # Assert
        self.assertTrue(decision.allowed)
        self.assertEqual("allowed", decision.reason)


if __name__ == "__main__":
    unittest.main()
