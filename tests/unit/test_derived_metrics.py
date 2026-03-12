from __future__ import annotations

import unittest


def _fact(
    metric_name: str,
    value: int | float,
    *,
    unit: str = "usd",
    scale: str = "ones",
    statement_basis: str = "income_statement",
    is_derived: bool = False,
    is_restatement: bool | None = None,
) -> object:
    from financial_agentic_rag.sql.normalization import MetricFact

    return MetricFact(
        metric_name=metric_name,
        value=value,
        unit=unit,
        scale=scale,
        statement_basis=statement_basis,
        is_derived=is_derived,
        is_restatement=is_restatement,
    )


class DerivedMetricTests(unittest.TestCase):
    def test_compute_yoy_growth_pct_returns_expected_result_shape(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts((_fact("revenue", 120, scale="millions"),))
        prior_period = normalize_metric_facts((_fact("revenue", 100, scale="millions"),))

        # Act
        result = compute_derived_metric(
            "yoy_growth_pct",
            current_period=current_period,
            prior_period=prior_period,
        )

        # Assert
        self.assertEqual("ok", result.status)
        self.assertEqual("yoy_growth_pct", result.metric_name)
        self.assertAlmostEqual(20.0, result.value or 0)
        self.assertEqual("percent", result.unit)
        self.assertEqual("percentage_points", result.scale)
        self.assertEqual("derived_metrics", result.statement_basis)
        self.assertTrue(result.is_derived)

    def test_compute_qoq_growth_pct_preserves_negative_growth(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts((_fact("revenue", 80, scale="millions"),))
        prior_period = normalize_metric_facts((_fact("revenue", 100, scale="millions"),))

        # Act
        result = compute_derived_metric(
            "qoq_growth_pct",
            current_period=current_period,
            prior_period=prior_period,
        )

        # Assert
        self.assertEqual("ok", result.status)
        self.assertAlmostEqual(-20.0, result.value or 0)
        self.assertEqual("percent", result.unit)
        self.assertEqual("percentage_points", result.scale)

    def test_compute_gross_margin_pct_preserves_negative_margin(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("revenue", 100, scale="millions"),
                _fact("cost_of_revenue", 120, scale="millions"),
            )
        )

        # Act
        result = compute_derived_metric("gross_margin_pct", current_period=current_period)

        # Assert
        self.assertEqual("ok", result.status)
        self.assertAlmostEqual(-20.0, result.value or 0)
        self.assertEqual("percent", result.unit)

    def test_compute_operating_margin_pct_returns_expected_value(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("revenue", 100, scale="millions"),
                _fact("operating_income", 15, scale="millions"),
            )
        )

        # Act
        result = compute_derived_metric("operating_margin_pct", current_period=current_period)

        # Assert
        self.assertEqual("ok", result.status)
        self.assertAlmostEqual(15.0, result.value or 0)
        self.assertEqual("percent", result.unit)

    def test_compute_free_cash_flow_uses_normalized_capex_sign(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact(
                    "operating_cash_flow",
                    500,
                    scale="millions",
                    statement_basis="cash_flow_statement",
                ),
                _fact(
                    "capital_expenditures",
                    -120,
                    scale="millions",
                    statement_basis="cash_flow_statement",
                ),
            )
        )

        # Act
        result = compute_derived_metric("free_cash_flow", current_period=current_period)

        # Assert
        self.assertEqual("ok", result.status)
        self.assertEqual(380_000_000, result.value)
        self.assertEqual("usd", result.unit)
        self.assertEqual("ones", result.scale)

    def test_compute_debt_to_equity_returns_ratio(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("total_debt", 150, scale="millions", statement_basis="balance_sheet"),
                _fact("total_equity", 50, scale="millions", statement_basis="balance_sheet"),
            )
        )

        # Act
        result = compute_derived_metric("debt_to_equity", current_period=current_period)

        # Assert
        self.assertEqual("ok", result.status)
        self.assertAlmostEqual(3.0, result.value or 0)
        self.assertEqual("ratio", result.unit)
        self.assertEqual("ones", result.scale)

    def test_compute_working_capital_change_returns_period_delta(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("working_capital", 250, scale="millions", statement_basis="balance_sheet"),
            )
        )
        prior_period = normalize_metric_facts(
            (
                _fact("working_capital", 300, scale="millions", statement_basis="balance_sheet"),
            )
        )

        # Act
        result = compute_derived_metric(
            "working_capital_change",
            current_period=current_period,
            prior_period=prior_period,
        )

        # Assert
        self.assertEqual("ok", result.status)
        self.assertEqual(-50_000_000, result.value)
        self.assertEqual("usd", result.unit)
        self.assertEqual("ones", result.scale)

    def test_compute_inventory_vs_revenue_growth_returns_gap_and_components(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("inventory", 600, scale="millions", statement_basis="balance_sheet"),
                _fact("revenue", 560, scale="millions", statement_basis="income_statement"),
            )
        )
        prior_period = normalize_metric_facts(
            (
                _fact("inventory", 500, scale="millions", statement_basis="balance_sheet"),
                _fact("revenue", 500, scale="millions", statement_basis="income_statement"),
            )
        )

        # Act
        result = compute_derived_metric(
            "inventory_vs_revenue_growth_pct",
            current_period=current_period,
            prior_period=prior_period,
        )

        # Assert
        self.assertEqual("ok", result.status)
        self.assertAlmostEqual(8.0, result.value or 0)
        self.assertEqual(
            {"inventory_growth_pct": 20.0, "revenue_growth_pct": 12.0},
            result.supporting_values,
        )
        self.assertEqual("percent", result.unit)

    def test_compute_yoy_growth_pct_returns_not_computable_without_prior_period(self) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts((_fact("revenue", 120, scale="millions"),))

        # Act
        result = compute_derived_metric("yoy_growth_pct", current_period=current_period)

        # Assert
        self.assertEqual("not_computable", result.status)
        self.assertIsNone(result.value)
        self.assertEqual("A prior period is required to compute growth.", result.reason)

    def test_compute_working_capital_change_returns_not_computable_without_prior_period(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (_fact("working_capital", 250, scale="millions", statement_basis="balance_sheet"),)
        )

        # Act
        result = compute_derived_metric("working_capital_change", current_period=current_period)

        # Assert
        self.assertEqual("not_computable", result.status)
        self.assertIsNone(result.value)
        self.assertEqual(
            "A prior period is required to compute working capital change.",
            result.reason,
        )

    def test_compute_inventory_vs_revenue_growth_returns_not_computable_without_prior_period(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("inventory", 600, scale="millions", statement_basis="balance_sheet"),
                _fact("revenue", 560, scale="millions", statement_basis="income_statement"),
            )
        )

        # Act
        result = compute_derived_metric(
            "inventory_vs_revenue_growth_pct",
            current_period=current_period,
        )

        # Assert
        self.assertEqual("not_computable", result.status)
        self.assertIsNone(result.value)
        self.assertEqual(
            "A prior period is required to compare inventory and revenue growth.",
            result.reason,
        )

    def test_compute_derived_metric_returns_not_computable_when_required_input_is_missing(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts((_fact("revenue", 100, scale="millions"),))

        # Act
        result = compute_derived_metric("gross_margin_pct", current_period=current_period)

        # Assert
        self.assertEqual("not_computable", result.status)
        self.assertIsNone(result.value)
        self.assertIn("cost_of_revenue", result.reason or "")

    def test_compute_yoy_growth_pct_returns_not_computable_when_prior_period_denominator_is_zero(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts((_fact("revenue", 10, scale="ones"),))
        prior_period = normalize_metric_facts((_fact("revenue", 0, scale="ones"),))

        # Act
        result = compute_derived_metric(
            "yoy_growth_pct",
            current_period=current_period,
            prior_period=prior_period,
        )

        # Assert
        self.assertEqual("not_computable", result.status)
        self.assertIsNone(result.value)
        self.assertEqual("revenue denominator is zero.", result.reason)

    def test_compute_inventory_vs_revenue_growth_rejects_zero_inventory_denominator(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("inventory", 10, scale="ones", statement_basis="balance_sheet"),
                _fact("revenue", 10, scale="ones", statement_basis="income_statement"),
            )
        )
        prior_period = normalize_metric_facts(
            (
                _fact("inventory", 0, scale="ones", statement_basis="balance_sheet"),
                _fact("revenue", 5, scale="ones", statement_basis="income_statement"),
            )
        )

        # Act
        result = compute_derived_metric(
            "inventory_vs_revenue_growth_pct",
            current_period=current_period,
            prior_period=prior_period,
        )

        # Assert
        self.assertEqual("not_computable", result.status)
        self.assertIsNone(result.value)
        self.assertEqual("inventory denominator is zero.", result.reason)

    def test_compute_inventory_vs_revenue_growth_rejects_zero_revenue_denominator(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("inventory", 10, scale="ones", statement_basis="balance_sheet"),
                _fact("revenue", 10, scale="ones", statement_basis="income_statement"),
            )
        )
        prior_period = normalize_metric_facts(
            (
                _fact("inventory", 5, scale="ones", statement_basis="balance_sheet"),
                _fact("revenue", 0, scale="ones", statement_basis="income_statement"),
            )
        )

        # Act
        result = compute_derived_metric(
            "inventory_vs_revenue_growth_pct",
            current_period=current_period,
            prior_period=prior_period,
        )

        # Assert
        self.assertEqual("not_computable", result.status)
        self.assertIsNone(result.value)
        self.assertEqual("revenue denominator is zero.", result.reason)

    def test_compute_gross_margin_pct_returns_not_computable_when_denominator_is_zero(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("revenue", 0, scale="ones"),
                _fact("cost_of_revenue", 10, scale="ones"),
            )
        )

        # Act
        result = compute_derived_metric("gross_margin_pct", current_period=current_period)

        # Assert
        self.assertEqual("not_computable", result.status)
        self.assertIsNone(result.value)
        self.assertIn("denominator", result.reason or "")

    def test_compute_debt_to_equity_returns_not_computable_when_equity_is_zero(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("total_debt", 150, scale="millions", statement_basis="balance_sheet"),
                _fact("total_equity", 0, scale="millions", statement_basis="balance_sheet"),
            )
        )

        # Act
        result = compute_derived_metric("debt_to_equity", current_period=current_period)

        # Assert
        self.assertEqual("not_computable", result.status)
        self.assertIsNone(result.value)
        self.assertEqual("total_equity denominator is zero.", result.reason)

    def test_compute_derived_metric_propagates_clarification_required_from_normalization(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.metrics.derived import compute_derived_metric
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        current_period = normalize_metric_facts(
            (
                _fact("revenue", 110, scale="millions", is_restatement=True),
                _fact("revenue", 120, scale="millions", is_restatement=True),
            )
        )
        prior_period = normalize_metric_facts((_fact("revenue", 100, scale="millions"),))

        # Act
        result = compute_derived_metric(
            "yoy_growth_pct",
            current_period=current_period,
            prior_period=prior_period,
        )

        # Assert
        self.assertEqual("clarification_required", result.status)
        self.assertIsNone(result.value)
        self.assertIn("revenue", result.reason or "")


if __name__ == "__main__":
    unittest.main()
