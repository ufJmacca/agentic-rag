from __future__ import annotations

import unittest


class ReportedMetricRegistryTests(unittest.TestCase):
    def test_registry_covers_required_reported_metrics_and_rollups(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.registry import REPORTED_METRIC_REGISTRY

        required_metrics = {
            "revenue",
            "cost_of_revenue",
            "operating_income",
            "operating_cash_flow",
            "capital_expenditures",
            "total_debt",
            "long_term_debt",
            "total_equity",
            "inventory",
            "working_capital",
            "short_term_debt",
            "current_assets",
            "current_liabilities",
        }

        # Act
        available_metrics = set(REPORTED_METRIC_REGISTRY)
        total_debt = REPORTED_METRIC_REGISTRY["total_debt"]
        working_capital = REPORTED_METRIC_REGISTRY["working_capital"]

        # Assert
        self.assertTrue(required_metrics.issubset(available_metrics))
        self.assertEqual(("short_term_debt", "long_term_debt"), total_debt.rollup_inputs)
        self.assertEqual(("current_assets", "current_liabilities"), working_capital.rollup_inputs)

    def test_resolve_metric_normalizes_common_finance_aliases(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.registry import resolve_metric

        # Act
        revenue = resolve_metric("sales")
        capex = resolve_metric("capex")
        equity = resolve_metric("shareholders' equity")
        working_capital = resolve_metric("working capital")

        # Assert
        self.assertEqual("revenue", revenue.canonical_name)
        self.assertEqual("capital_expenditures", capex.canonical_name)
        self.assertEqual("total_equity", equity.canonical_name)
        self.assertEqual("working_capital", working_capital.canonical_name)


if __name__ == "__main__":
    unittest.main()
