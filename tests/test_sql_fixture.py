from __future__ import annotations

import unittest
from dataclasses import asdict

from financial_agentic_rag.contracts import FINANCE_CONTRACT


class FixtureSqlWarehouseAdapterTests(unittest.TestCase):
    def test_catalog_exposes_resolution_period_and_query_fixtures(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter

        adapter = FixtureSqlWarehouseAdapter()

        # Act
        ambiguous_matches = adapter.resolve_company("delta")
        fiscal_periods = adapter.list_fiscal_periods("nvda")
        query_ids = tuple(query.query_id for query in adapter.catalog.queries)

        # Assert
        self.assertEqual(("DAL", "DLA"), tuple(match.ticker for match in ambiguous_matches))
        self.assertEqual("Q4 FY2025", fiscal_periods[0].label)
        self.assertIn("nvda_gross_margin_last_eight_quarters", query_ids)
        self.assertIn("amzn_operating_income_segment_last_four_quarters", query_ids)
        self.assertIn("orcl_missing_period_no_data", query_ids)
        self.assertIn("tsla_inventory_vs_revenue_growth_mismatch", query_ids)

    def test_execute_supports_query_id_and_contract_shaped_rows(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter

        adapter = FixtureSqlWarehouseAdapter()

        # Act
        by_id = adapter.execute("nvda_gross_margin_last_eight_quarters")
        by_sql = adapter.execute(by_id.sql)

        # Assert
        self.assertEqual("finance_v1", by_id.contract_id)
        self.assertEqual(by_id.query_id, by_sql.query_id)
        self.assertEqual(by_id.rows, by_sql.rows)
        self.assertEqual(8, len(by_id.rows))
        self.assertEqual("gross_margin_pct", by_id.metric_name)
        self.assertEqual("percent", by_id.units["value"])
        first_row = asdict(by_id.rows[0])
        self.assertTrue(set(FINANCE_CONTRACT.required_fields).issubset(first_row))
        self.assertFalse(first_row["is_derived"])

    def test_execute_returns_segment_rows_for_amazon_fixture(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter

        adapter = FixtureSqlWarehouseAdapter()

        # Act
        result = adapter.execute("amzn_operating_income_segment_last_four_quarters")
        q4_rows = tuple(row for row in result.rows if row.fiscal_period == "Q4 FY2025")
        q4_values = {row.segment_name: row.value for row in q4_rows}

        # Assert
        self.assertEqual("segment_reporting", result.statement_basis)
        self.assertEqual("segment_name", result.columns[-1])
        self.assertEqual("usd_millions", result.units["value"])
        self.assertEqual(12, len(result.rows))
        self.assertTrue(all(row.segment_name is not None for row in result.rows))
        self.assertEqual(
            ("AWS", "International", "North America"),
            tuple(sorted(row.segment_name for row in q4_rows if row.segment_name is not None)),
        )
        self.assertEqual(11800, q4_values["AWS"])
        self.assertGreater(q4_values["AWS"], q4_values["North America"])

    def test_execute_returns_derived_mismatch_rows_for_tesla_fixture(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter

        adapter = FixtureSqlWarehouseAdapter()

        # Act
        result = adapter.execute("tsla_inventory_vs_revenue_growth_mismatch")
        q2_rows = tuple(row for row in result.rows if row.fiscal_period == "Q2 FY2025")
        q1_rows = tuple(row for row in result.rows if row.fiscal_period == "Q1 FY2025")
        q2_metrics = {row.metric_name: row.value for row in q2_rows}
        q1_metrics = {row.metric_name: row.value for row in q1_rows}

        # Assert
        self.assertEqual("inventory_vs_revenue_growth", result.metric_name)
        self.assertEqual("derived_metrics", result.statement_basis)
        self.assertEqual(4, len(result.rows))
        self.assertTrue(all(row.is_derived for row in result.rows))
        self.assertEqual(
            {"inventory_growth_pct": 24.0, "revenue_growth_pct": 11.0},
            q2_metrics,
        )
        self.assertEqual(
            {"inventory_growth_pct": 20.0, "revenue_growth_pct": 12.0},
            q1_metrics,
        )
        self.assertGreater(q2_metrics["inventory_growth_pct"], q2_metrics["revenue_growth_pct"])
        self.assertGreater(q1_metrics["inventory_growth_pct"], q1_metrics["revenue_growth_pct"])

    def test_execute_returns_empty_rows_for_known_no_data_fixture(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter

        adapter = FixtureSqlWarehouseAdapter()

        # Act
        result = adapter.execute("orcl_missing_period_no_data")

        # Assert
        self.assertEqual("orcl_missing_period_no_data", result.query_id)
        self.assertEqual((), result.rows)
        self.assertEqual(("company_id", "fiscal_period", "metric_name", "value"), result.columns)


if __name__ == "__main__":
    unittest.main()
