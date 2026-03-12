from __future__ import annotations

import unittest

from financial_agentic_rag.sql.executor import SqlExecutionResult, SqlResultRow


def build_point_in_time_result() -> SqlExecutionResult:
    return SqlExecutionResult(
        result_id="result_amzn_operating_income_point",
        query_hash="hash_amzn_operating_income_point",
        sql=(
            "SELECT fiscal_period, value FROM finance_v1.finance_facts "
            "WHERE company_id = 'amzn' AND metric_name = 'operating_income'"
        ),
        columns=(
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
        units={"value": "usd_millions"},
        currency="USD",
        fiscal_labels=("Q4 FY2025",),
        rows=(
            SqlResultRow(
                row_id="result_amzn_operating_income_point_row_001",
                values={
                    "company_id": "amzn",
                    "company_name": "Amazon.com, Inc.",
                    "ticker": "AMZN",
                    "fiscal_period": "Q4 FY2025",
                    "statement_basis": "income_statement",
                    "metric_name": "operating_income",
                    "value": 17400,
                    "unit": "usd_millions",
                    "scale": "millions",
                    "is_derived": False,
                },
            ),
        ),
    )


def build_trend_result() -> SqlExecutionResult:
    return SqlExecutionResult(
        result_id="result_nvda_margin_trend",
        query_hash="hash_nvda_margin_trend",
        sql=(
            "SELECT fiscal_period, value FROM finance_v1.finance_facts "
            "WHERE company_id = 'nvda' AND metric_name = 'gross_margin_pct'"
        ),
        columns=(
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
        units={"value": "percent"},
        currency=None,
        fiscal_labels=("Q2 FY2026", "Q3 FY2026"),
        rows=(
            SqlResultRow(
                row_id="result_nvda_margin_trend_row_001",
                values={
                    "company_id": "nvda",
                    "company_name": "NVIDIA Corporation",
                    "ticker": "NVDA",
                    "fiscal_period": "Q2 FY2026",
                    "statement_basis": "income_statement",
                    "metric_name": "gross_margin_pct",
                    "value": 76.3,
                    "unit": "percent",
                    "scale": "percentage_points",
                    "is_derived": False,
                },
            ),
            SqlResultRow(
                row_id="result_nvda_margin_trend_row_002",
                values={
                    "company_id": "nvda",
                    "company_name": "NVIDIA Corporation",
                    "ticker": "NVDA",
                    "fiscal_period": "Q3 FY2026",
                    "statement_basis": "income_statement",
                    "metric_name": "gross_margin_pct",
                    "value": 78.4,
                    "unit": "percent",
                    "scale": "percentage_points",
                    "is_derived": False,
                },
            ),
        ),
    )


def build_segment_snapshot_result() -> SqlExecutionResult:
    return SqlExecutionResult(
        result_id="result_amzn_segment_snapshot",
        query_hash="hash_amzn_segment_snapshot",
        sql=(
            "SELECT fiscal_period, segment_name, value FROM finance_v1.finance_facts "
            "WHERE company_id = 'amzn' AND metric_name = 'operating_income'"
        ),
        columns=(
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
        units={"value": "usd_millions"},
        currency="USD",
        fiscal_labels=("Q4 FY2025",),
        rows=(
            SqlResultRow(
                row_id="result_amzn_segment_snapshot_row_001",
                values={
                    "company_id": "amzn",
                    "company_name": "Amazon.com, Inc.",
                    "ticker": "AMZN",
                    "fiscal_period": "Q4 FY2025",
                    "statement_basis": "segment_reporting",
                    "metric_name": "operating_income",
                    "value": 11800,
                    "unit": "usd_millions",
                    "scale": "millions",
                    "is_derived": False,
                    "segment_name": "AWS",
                },
            ),
            SqlResultRow(
                row_id="result_amzn_segment_snapshot_row_002",
                values={
                    "company_id": "amzn",
                    "company_name": "Amazon.com, Inc.",
                    "ticker": "AMZN",
                    "fiscal_period": "Q4 FY2025",
                    "statement_basis": "segment_reporting",
                    "metric_name": "operating_income",
                    "value": 6900,
                    "unit": "usd_millions",
                    "scale": "millions",
                    "is_derived": False,
                    "segment_name": "North America",
                },
            ),
        ),
    )


def build_non_chartable_result() -> SqlExecutionResult:
    return SqlExecutionResult(
        result_id="result_amzn_statement_breakout",
        query_hash="hash_amzn_statement_breakout",
        sql=(
            "SELECT statement_basis, value FROM finance_v1.finance_facts "
            "WHERE company_id = 'amzn' AND metric_name = 'operating_income'"
        ),
        columns=(
            "company_id",
            "company_name",
            "metric_name",
            "statement_basis",
            "value",
            "unit",
            "scale",
            "is_derived",
        ),
        units={"value": "usd_millions"},
        currency="USD",
        fiscal_labels=(),
        rows=(
            SqlResultRow(
                row_id="result_amzn_statement_breakout_row_001",
                values={
                    "company_id": "amzn",
                    "company_name": "Amazon.com, Inc.",
                    "metric_name": "operating_income",
                    "statement_basis": "income_statement",
                    "value": 17400,
                    "unit": "usd_millions",
                    "scale": "millions",
                    "is_derived": False,
                },
            ),
            SqlResultRow(
                row_id="result_amzn_statement_breakout_row_002",
                values={
                    "company_id": "amzn",
                    "company_name": "Amazon.com, Inc.",
                    "metric_name": "operating_income",
                    "statement_basis": "segment_reporting",
                    "value": 11800,
                    "unit": "usd_millions",
                    "scale": "millions",
                    "is_derived": False,
                },
            ),
        ),
    )


class A2UIBuilderTests(unittest.TestCase):
    def test_returns_none_without_sql_backed_results(self) -> None:
        # Arrange
        from financial_agentic_rag.a2ui.builder import build_a2ui_payload

        # Act
        payload = build_a2ui_payload(None)

        # Assert
        self.assertIsNone(payload)

    def test_point_in_time_result_emits_table_and_kpi_card_only(self) -> None:
        # Arrange
        from financial_agentic_rag.a2ui.builder import build_a2ui_payload
        from financial_agentic_rag.synthesis.grounding import build_sql_cell_ref

        sql_result = build_point_in_time_result()

        # Act
        payload = build_a2ui_payload(sql_result)

        # Assert
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual("0.9", payload["version"])
        self.assertEqual(
            ["table", "kpi_card"],
            [component["kind"] for component in payload["components"]],
        )
        table = payload["components"][0]
        self.assertEqual("table:result_amzn_operating_income_point", table["component_id"])
        self.assertEqual("Operating Income Results", table["title"])
        self.assertEqual(
            {
                "sql_result_id": sql_result.result_id,
                "query_hash": sql_result.query_hash,
            },
            table["source"],
        )
        self.assertEqual(
            {
                "key": "value",
                "label": "Value",
                "unit": "usd_millions",
            },
            table["columns"][6],
        )
        self.assertEqual(
            "result_amzn_operating_income_point_row_001",
            table["rows"][0]["row_id"],
        )

        kpi_card = payload["components"][1]
        self.assertEqual("kpi_card:result_amzn_operating_income_point", kpi_card["component_id"])
        self.assertEqual("Operating Income", kpi_card["title"])
        self.assertEqual(
            {
                "sql_result_id": sql_result.result_id,
                "query_hash": sql_result.query_hash,
            },
            kpi_card["source"],
        )
        self.assertEqual("operating_income", kpi_card["metric"])
        self.assertEqual(17400, kpi_card["value"])
        self.assertEqual("usd_millions", kpi_card["unit"])
        self.assertEqual("Q4 FY2025", kpi_card["period_label"])
        self.assertEqual(
            build_sql_cell_ref(
                sql_result.result_id,
                sql_result.rows[0].row_id,
                "value",
            ),
            kpi_card["sql_cell_ref"],
        )

    def test_multi_period_result_emits_table_and_line_chart(self) -> None:
        # Arrange
        from financial_agentic_rag.a2ui.builder import build_a2ui_payload

        sql_result = build_trend_result()

        # Act
        payload = build_a2ui_payload(sql_result)

        # Assert
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(
            ["table", "line_chart"],
            [component["kind"] for component in payload["components"]],
        )
        line_chart = payload["components"][1]
        self.assertEqual(
            ["Q2 FY2026", "Q3 FY2026"],
            [point["label"] for point in line_chart["series"][0]["points"]],
        )

    def test_single_period_category_breakout_emits_table_and_bar_chart(self) -> None:
        # Arrange
        from financial_agentic_rag.a2ui.builder import build_a2ui_payload
        from financial_agentic_rag.synthesis.grounding import build_sql_cell_ref

        sql_result = build_segment_snapshot_result()

        # Act
        payload = build_a2ui_payload(sql_result)

        # Assert
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(
            ["table", "bar_chart"],
            [component["kind"] for component in payload["components"]],
        )
        table = payload["components"][0]
        self.assertEqual(
            {
                "sql_result_id": sql_result.result_id,
                "query_hash": sql_result.query_hash,
            },
            table["source"],
        )
        bar_chart = payload["components"][1]
        self.assertEqual("bar_chart:result_amzn_segment_snapshot", bar_chart["component_id"])
        self.assertEqual("Operating Income by Segment Name", bar_chart["title"])
        self.assertEqual(
            {
                "sql_result_id": sql_result.result_id,
                "query_hash": sql_result.query_hash,
            },
            bar_chart["source"],
        )
        self.assertEqual(
            {"key": "segment_name", "label": "Segment Name"},
            bar_chart["x_axis"],
        )
        self.assertEqual(
            {
                "key": "value",
                "label": "Operating Income",
                "unit": "usd_millions",
            },
            bar_chart["y_axis"],
        )
        self.assertEqual(
            ["AWS", "North America"],
            [bar["category"] for bar in bar_chart["bars"]],
        )
        self.assertEqual(
            [
                build_sql_cell_ref(sql_result.result_id, sql_result.rows[0].row_id, "value"),
                build_sql_cell_ref(sql_result.result_id, sql_result.rows[1].row_id, "value"),
            ],
            [bar["sql_cell_ref"] for bar in bar_chart["bars"]],
        )

    def test_non_chartable_sql_shape_emits_only_mandatory_table(self) -> None:
        # Arrange
        from financial_agentic_rag.a2ui.builder import build_a2ui_payload

        sql_result = build_non_chartable_result()

        # Act
        payload = build_a2ui_payload(sql_result)

        # Assert
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(
            ["table"],
            [component["kind"] for component in payload["components"]],
        )
        self.assertEqual(
            {
                "sql_result_id": sql_result.result_id,
                "query_hash": sql_result.query_hash,
            },
            payload["components"][0]["source"],
        )


if __name__ == "__main__":
    unittest.main()
