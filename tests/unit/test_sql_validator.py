from __future__ import annotations

import unittest


class SqlValidationTests(unittest.TestCase):
    def test_accepts_read_only_select_against_allowlisted_finance_schema(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = (
            "SELECT company_id, fiscal_period, value "
            "FROM finance_v1.finance_facts "
            "WHERE metric_name = 'revenue' "
            "AND company_id = 'nvda' "
            "AND fiscal_period IN ('Q4 FY2025', 'Q3 FY2025')"
        )
        context = SqlValidationContext(
            intent="trend",
            require_company_constraint=True,
            require_period_constraint=True,
        )

        # Act
        validated = validate_sql(statement, context=context)

        # Assert
        self.assertEqual(statement, validated.sql)
        self.assertEqual(64, len(validated.query_hash))

    def test_accepts_with_select_rollup_query(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = (
            "WITH metric_inputs AS ("
            "SELECT company_id, fiscal_period, metric_name, value "
            "FROM finance_v1.finance_facts "
            "WHERE metric_name IN ('current_assets', 'current_liabilities') "
            "AND company_id = 'nvda' "
            "AND fiscal_period = 'Q4 FY2025'"
            ") "
            "SELECT company_id, fiscal_period, "
            "SUM(CASE "
            "WHEN metric_name = 'current_assets' THEN value "
            "WHEN metric_name = 'current_liabilities' THEN -value "
            "ELSE 0 END) AS value "
            "FROM metric_inputs "
            "GROUP BY company_id, fiscal_period"
        )
        context = SqlValidationContext(
            intent="trend",
            require_company_constraint=True,
            require_period_constraint=True,
        )

        # Act
        validated = validate_sql(statement, context=context)

        # Assert
        self.assertEqual(statement, validated.sql)
        self.assertEqual(64, len(validated.query_hash))

    def test_rejects_multi_statement_text(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = "SELECT * FROM finance_v1.finance_facts; SELECT * FROM finance_v1.finance_facts"
        context = SqlValidationContext(intent="trend")

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "single statement"):
            validate_sql(statement, context=context)

    def test_rejects_write_statements(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = "DELETE FROM finance_v1.finance_facts WHERE company_id = 'nvda'"
        context = SqlValidationContext(intent="trend")

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "read-only"):
            validate_sql(statement, context=context)

    def test_rejects_ddl_statements(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = (
            "CREATE TABLE finance_v1.finance_facts_snapshot AS "
            "SELECT * FROM finance_v1.finance_facts"
        )
        context = SqlValidationContext(intent="trend")

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "read-only"):
            validate_sql(statement, context=context)

    def test_rejects_nested_mutating_statements_in_ctes(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        context = SqlValidationContext(intent="trend")
        statements = (
            "WITH doomed AS (DELETE FROM finance_v1.finance_facts WHERE company_id = 'nvda') "
            "SELECT * FROM finance_v1.finance_facts "
            "WHERE company_id = 'nvda' AND fiscal_period = 'Q4 FY2025'",
            "WITH doomed AS (INSERT INTO finance_v1.finance_facts "
            "SELECT * FROM finance_v1.finance_facts) "
            "SELECT * FROM finance_v1.finance_facts "
            "WHERE company_id = 'nvda' AND fiscal_period = 'Q4 FY2025'",
            "WITH doomed AS (UPDATE finance_v1.finance_facts SET value = 1) "
            "SELECT * FROM finance_v1.finance_facts "
            "WHERE company_id = 'nvda' AND fiscal_period = 'Q4 FY2025'",
            "WITH doomed AS (CREATE TABLE finance_v1.finance_facts_snapshot AS "
            "SELECT * FROM finance_v1.finance_facts) "
            "SELECT * FROM finance_v1.finance_facts "
            "WHERE company_id = 'nvda' AND fiscal_period = 'Q4 FY2025'",
        )

        # Act / Assert
        for statement in statements:
            with self.subTest(statement=statement):
                with self.assertRaisesRegex(ValueError, "read-only"):
                    validate_sql(statement, context=context)

    def test_rejects_disallowed_schema_or_table(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = "SELECT * FROM analytics.finance_facts WHERE company_id = 'nvda'"
        context = SqlValidationContext(intent="trend")

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "allowlisted"):
            validate_sql(statement, context=context)

    def test_rejects_non_allowlisted_table_within_finance_schema(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = "SELECT * FROM finance_v1.audit_log WHERE company_id = 'nvda'"
        context = SqlValidationContext(intent="trend")

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "allowlisted"):
            validate_sql(statement, context=context)

    def test_rejects_unsafe_join_without_predicate(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = (
            "SELECT facts.company_id, periods.label "
            "FROM finance_v1.finance_facts AS facts "
            "JOIN finance_v1.fiscal_period_dim AS periods"
        )
        context = SqlValidationContext(intent="trend")

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "unsafe join"):
            validate_sql(statement, context=context)

    def test_rejects_missing_company_constraint_when_intent_requires_it(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = (
            "SELECT company_id, fiscal_period, value "
            "FROM finance_v1.finance_facts "
            "WHERE metric_name = 'revenue' "
            "AND fiscal_period = 'Q4 FY2025'"
        )
        context = SqlValidationContext(
            intent="trend",
            require_company_constraint=True,
            require_period_constraint=True,
        )

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "company constraint"):
            validate_sql(statement, context=context)

    def test_rejects_missing_period_constraint_when_intent_requires_it(self) -> None:
        # Arrange
        from financial_agentic_rag.sql.validator import SqlValidationContext, validate_sql

        statement = (
            "SELECT company_id, fiscal_period, value "
            "FROM finance_v1.finance_facts "
            "WHERE metric_name = 'revenue' "
            "AND company_id = 'nvda'"
        )
        context = SqlValidationContext(
            intent="ranking",
            require_period_constraint=True,
        )

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "period constraint"):
            validate_sql(statement, context=context)


if __name__ == "__main__":
    unittest.main()
