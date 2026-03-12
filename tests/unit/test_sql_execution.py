from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path


class _RecordingWarehouse:
    def __init__(self, *, expected_statement: str, result: object) -> None:
        self.expected_statement = expected_statement
        self.result = result
        self.seen_statements: list[str] = []

    def execute(self, statement: str) -> object:
        self.seen_statements.append(statement)
        if statement != self.expected_statement:
            raise AssertionError(f"Unexpected SQL: {statement!r}")
        return self.result


class SqlPlanningAndExecutionTests(unittest.TestCase):
    def test_rollup_plan_renders_allowlisted_with_select_sql(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.planner import build_sql_plan
        from financial_agentic_rag.sql.renderer import render_sql

        plan = build_sql_plan(
            metric_name="working_capital",
            intent="trend",
            company_ids=("nvda",),
            period_labels=("Q4 FY2025",),
        )

        # Act
        statement = render_sql(plan)

        # Assert
        self.assertTrue(statement.startswith("WITH "))
        self.assertIn("FROM finance_v1.finance_facts", statement)
        self.assertIn("'current_assets'", statement)
        self.assertIn("'current_liabilities'", statement)

    def test_executor_uses_rendered_sql_for_reported_metric_scope(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FinanceFactRow, SqlFixtureResult
        from financial_agentic_rag.sql.executor import SqlExecutor
        from financial_agentic_rag.sql.planner import build_sql_plan
        from financial_agentic_rag.sql.renderer import render_sql

        plan = build_sql_plan(
            metric_name="revenue",
            intent="trend",
            company_ids=("nvda",),
            period_labels=("Q4 FY2025", "Q3 FY2025"),
        )
        statement = render_sql(plan)
        warehouse = _RecordingWarehouse(
            expected_statement=statement,
            result=SqlFixtureResult(
                query_id="nvda_revenue_last_two_quarters",
                sql=statement,
                columns=plan.select_columns,
                metric_name="revenue",
                statement_basis="income_statement",
                units={"value": "usd_millions"},
                rows=(
                    FinanceFactRow(
                        company_id="nvda",
                        company_name="NVIDIA Corporation",
                        ticker="NVDA",
                        fiscal_period="Q4 FY2025",
                        statement_basis="income_statement",
                        metric_name="revenue",
                        value=22100,
                        unit="usd_millions",
                        scale="millions",
                        is_derived=False,
                    ),
                    FinanceFactRow(
                        company_id="nvda",
                        company_name="NVIDIA Corporation",
                        ticker="NVDA",
                        fiscal_period="Q3 FY2025",
                        statement_basis="income_statement",
                        metric_name="revenue",
                        value=18100,
                        unit="usd_millions",
                        scale="millions",
                        is_derived=False,
                    ),
                ),
            ),
        )
        executor = SqlExecutor(warehouse=warehouse)

        self.assertIn("FROM finance_v1.finance_facts", statement)
        self.assertIn("metric_name = 'revenue'", statement)
        self.assertIn("company_id = 'nvda'", statement)
        self.assertIn("fiscal_period IN ('Q4 FY2025', 'Q3 FY2025')", statement)

        # Act
        result = executor.execute(plan)

        # Assert
        self.assertEqual([statement], warehouse.seen_statements)
        self.assertEqual(("Q4 FY2025", "Q3 FY2025"), result.fiscal_labels)
        self.assertEqual(22100, result.rows[0].values["value"])
        self.assertEqual("revenue", result.rows[0].values["metric_name"])

    def test_executor_rollup_uses_rendered_sql_and_preserves_derived_value(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.sql.executor import SqlExecutor
        from financial_agentic_rag.sql.planner import build_sql_plan
        from financial_agentic_rag.sql.renderer import render_sql

        plan = build_sql_plan(
            metric_name="working_capital",
            intent="trend",
            company_ids=("nvda",),
            period_labels=("Q4 FY2025",),
        )
        statement = render_sql(plan)
        fixture_catalog = {
            "companies": [],
            "fiscal_periods": [],
            "queries": [
                {
                    "query_id": "balance_sheet_inputs",
                    "sql": "SELECT * FROM finance_facts",
                    "columns": (
                        "company_id",
                        "company_name",
                        "ticker",
                        "fiscal_period",
                        "statement_basis",
                        "metric_name",
                        "value",
                        "unit",
                        "scale",
                        "is_derived",
                    ),
                    "metric_name": "current_assets",
                    "statement_basis": "balance_sheet",
                    "units": {"value": "usd_millions"},
                    "rows": [
                        {
                            "company_id": "nvda",
                            "company_name": "NVIDIA Corporation",
                            "ticker": "NVDA",
                            "fiscal_period": "Q4 FY2025",
                            "statement_basis": "balance_sheet",
                            "metric_name": "current_assets",
                            "value": 5200,
                            "unit": "usd_millions",
                            "scale": "millions",
                            "is_derived": False,
                        },
                        {
                            "company_id": "nvda",
                            "company_name": "NVIDIA Corporation",
                            "ticker": "NVDA",
                            "fiscal_period": "Q4 FY2025",
                            "statement_basis": "balance_sheet",
                            "metric_name": "current_liabilities",
                            "value": 3800,
                            "unit": "usd_millions",
                            "scale": "millions",
                            "is_derived": False,
                        },
                        {
                            "company_id": "nvda",
                            "company_name": "NVIDIA Corporation",
                            "ticker": "NVDA",
                            "fiscal_period": "Q3 FY2025",
                            "statement_basis": "balance_sheet",
                            "metric_name": "current_assets",
                            "value": 4700,
                            "unit": "usd_millions",
                            "scale": "millions",
                            "is_derived": False,
                        },
                        {
                            "company_id": "amd",
                            "company_name": "Advanced Micro Devices, Inc.",
                            "ticker": "AMD",
                            "fiscal_period": "Q4 FY2025",
                            "statement_basis": "balance_sheet",
                            "metric_name": "current_assets",
                            "value": 2100,
                            "unit": "usd_millions",
                            "scale": "millions",
                            "is_derived": False,
                        },
                    ],
                }
            ],
        }

        self.assertTrue(statement.startswith("WITH "))
        self.assertIn("FROM finance_v1.finance_facts", statement)
        self.assertIn("metric_name IN ('current_assets', 'current_liabilities')", statement)
        self.assertIn("company_id = 'nvda'", statement)
        self.assertIn("fiscal_period = 'Q4 FY2025'", statement)
        self.assertIn("'working_capital' AS metric_name", statement)
        self.assertIn(
            "SUM(CASE WHEN metric_name = 'current_assets' THEN value "
            "WHEN metric_name = 'current_liabilities' THEN -value "
            "ELSE 0 END) AS value",
            statement,
        )

        # Act
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture_path = Path(temp_dir) / "catalog.json"
            fixture_path.write_text(json.dumps(fixture_catalog), encoding="utf-8")
            warehouse = FixtureSqlWarehouseAdapter(fixture_path=fixture_path)
            executor = SqlExecutor(warehouse=warehouse)
            result = executor.execute(plan)

        # Assert
        self.assertEqual(1, len(result.rows))
        self.assertEqual(1400, result.rows[0].values["value"])
        self.assertTrue(result.rows[0].values["is_derived"])
        self.assertEqual("working_capital", result.rows[0].values["metric_name"])

    def test_executor_returns_stable_contract_shaped_trend_results(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.sql.executor import SqlExecutor
        from financial_agentic_rag.sql.planner import build_sql_plan

        warehouse = FixtureSqlWarehouseAdapter()
        executor = SqlExecutor(warehouse=warehouse)
        plan = build_sql_plan(
            metric_name="operating_income",
            intent="trend",
            company_ids=("amzn",),
            period_labels=("Q4 FY2025", "Q3 FY2025", "Q2 FY2025", "Q1 FY2025"),
            dimension="segment_name",
        )

        # Act
        first_result = executor.execute(plan)
        second_result = executor.execute(plan)

        # Assert
        self.assertEqual(first_result.result_id, second_result.result_id)
        self.assertEqual(first_result.query_hash, second_result.query_hash)
        self.assertEqual(first_result.rows[0].row_id, second_result.rows[0].row_id)
        self.assertEqual(
            (
                "company_id",
                "company_name",
                "ticker",
                "fiscal_period",
                "statement_basis",
                "metric_name",
                "value",
                "unit",
                "scale",
                "is_derived",
                "segment_name",
            ),
            first_result.columns,
        )
        self.assertEqual("usd_millions", first_result.units["value"])
        self.assertEqual("USD", first_result.currency)
        self.assertEqual(
            ("Q4 FY2025", "Q3 FY2025", "Q2 FY2025", "Q1 FY2025"),
            first_result.fiscal_labels,
        )
        self.assertEqual(12, len(first_result.rows))
        self.assertEqual("AWS", first_result.rows[0].values["segment_name"])
        self.assertEqual(11800, first_result.rows[0].values["value"])

    def test_ranking_requests_default_to_top_ten_when_limit_is_unspecified(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.sql.executor import SqlExecutor
        from financial_agentic_rag.sql.planner import build_sql_plan
        from financial_agentic_rag.sql.renderer import render_sql

        warehouse = FixtureSqlWarehouseAdapter()
        executor = SqlExecutor(warehouse=warehouse)
        plan = build_sql_plan(
            metric_name="operating_income",
            intent="ranking",
            company_ids=("amzn",),
            period_labels=("Q4 FY2025", "Q3 FY2025", "Q2 FY2025", "Q1 FY2025"),
            dimension="segment_name",
        )

        # Act
        statement = render_sql(plan)
        result = executor.execute(plan)
        ranked_values = tuple(row.values["value"] for row in result.rows)

        # Assert
        self.assertEqual(10, plan.limit)
        self.assertIn("LIMIT 10", statement)
        self.assertEqual(10, len(result.rows))
        self.assertEqual(tuple(sorted(ranked_values, reverse=True)), ranked_values)


if __name__ == "__main__":
    unittest.main()
