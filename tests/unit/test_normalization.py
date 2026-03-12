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


class MetricNormalizationTests(unittest.TestCase):
    def test_normalize_metric_facts_scales_currency_rows_to_base_units(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        rows = (_fact("revenue", 2, unit="usd", scale="billions"),)

        # Act
        outcome = normalize_metric_facts(rows)

        # Assert
        self.assertEqual("ok", outcome.status)
        self.assertEqual(2_000_000_000, outcome.facts["revenue"].value)
        self.assertEqual("usd", outcome.facts["revenue"].unit)
        self.assertEqual("ones", outcome.facts["revenue"].scale)

    def test_normalize_metric_facts_normalizes_negative_capex_to_positive_outflow(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        rows = (
            _fact(
                "capital_expenditures",
                -125,
                unit="usd",
                scale="millions",
                statement_basis="cash_flow_statement",
            ),
        )

        # Act
        outcome = normalize_metric_facts(rows)

        # Assert
        self.assertEqual("ok", outcome.status)
        self.assertEqual(125_000_000, outcome.facts["capital_expenditures"].value)
        self.assertEqual("usd", outcome.facts["capital_expenditures"].unit)
        self.assertEqual("ones", outcome.facts["capital_expenditures"].scale)

    def test_normalize_metric_facts_prefers_restated_rows_when_available(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        rows = (
            _fact("revenue", 100, unit="usd", scale="millions", is_restatement=False),
            _fact("revenue", 110, unit="usd", scale="millions", is_restatement=True),
        )

        # Act
        outcome = normalize_metric_facts(rows)

        # Assert
        self.assertEqual("ok", outcome.status)
        self.assertEqual(110_000_000, outcome.facts["revenue"].value)
        self.assertTrue(outcome.facts["revenue"].is_restatement)

    def test_normalize_metric_facts_deduplicates_equivalent_restated_rows_after_scaling(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        rows = (
            _fact("revenue", 2, unit="usd", scale="billions", is_restatement=True),
            _fact("revenue", 2_000, unit="usd", scale="millions", is_restatement=True),
        )

        # Act
        outcome = normalize_metric_facts(rows)

        # Assert
        self.assertEqual("ok", outcome.status)
        self.assertEqual(2_000_000_000, outcome.facts["revenue"].value)
        self.assertTrue(outcome.facts["revenue"].is_restatement)

    def test_normalize_metric_facts_returns_clarification_required_for_conflicting_restated_rows(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        rows = (
            _fact("revenue", 110, unit="usd", scale="millions", is_restatement=True),
            _fact("revenue", 120, unit="usd", scale="millions", is_restatement=True),
        )

        # Act
        outcome = normalize_metric_facts(rows)

        # Assert
        self.assertEqual("clarification_required", outcome.status)
        self.assertEqual({}, outcome.facts)
        self.assertIn("revenue", outcome.reason or "")

    def test_normalize_metric_facts_prefers_modeled_total_debt_over_derived_rollup(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        rows = (
            _fact("total_debt", 1_400, unit="usd", scale="millions", is_derived=False),
            _fact(
                "total_debt",
                1_500,
                unit="usd",
                scale="millions",
                statement_basis="derived_metrics",
                is_derived=True,
            ),
        )

        # Act
        outcome = normalize_metric_facts(rows)

        # Assert
        self.assertEqual("ok", outcome.status)
        self.assertEqual(1_400_000_000, outcome.facts["total_debt"].value)
        self.assertFalse(outcome.facts["total_debt"].is_derived)

    def test_normalize_metric_facts_prefers_modeled_working_capital_over_derived_rollup(
        self,
    ) -> None:
        # Arrange
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        rows = (
            _fact("working_capital", 250, unit="usd", scale="millions", is_derived=False),
            _fact(
                "working_capital",
                275,
                unit="usd",
                scale="millions",
                statement_basis="derived_metrics",
                is_derived=True,
            ),
        )

        # Act
        outcome = normalize_metric_facts(rows)

        # Assert
        self.assertEqual("ok", outcome.status)
        self.assertEqual(250_000_000, outcome.facts["working_capital"].value)
        self.assertFalse(outcome.facts["working_capital"].is_derived)

    def test_normalize_metric_facts_preserves_zero_and_negative_values(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        rows = (
            _fact("working_capital", 0, unit="usd", scale="ones", statement_basis="balance_sheet"),
            _fact(
                "operating_income",
                -50,
                unit="usd",
                scale="millions",
                statement_basis="income_statement",
            ),
        )

        # Act
        outcome = normalize_metric_facts(rows)

        # Assert
        self.assertEqual("ok", outcome.status)
        self.assertEqual(0, outcome.facts["working_capital"].value)
        self.assertEqual(-50_000_000, outcome.facts["operating_income"].value)

    def test_normalize_metric_facts_returns_not_computable_for_empty_rows(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.normalization import normalize_metric_facts

        # Act
        outcome = normalize_metric_facts(())

        # Assert
        self.assertEqual("not_computable", outcome.status)
        self.assertEqual({}, outcome.facts)
        self.assertIn("No numeric facts", outcome.reason or "")


if __name__ == "__main__":
    unittest.main()
