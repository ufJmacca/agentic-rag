from __future__ import annotations

import unittest


class CompanyResolutionTests(unittest.TestCase):
    def test_normalizes_ticker_aliases_from_the_question(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.resolution.entities import resolve_companies

        warehouse = FixtureSqlWarehouseAdapter()

        # Act
        resolution = resolve_companies(
            "Show NVDA gross margin over the last four quarters.",
            warehouse=warehouse,
        )

        # Assert
        self.assertEqual("ok", resolution.status)
        self.assertEqual("company_question_match", resolution.reason)
        self.assertEqual(("NVDA",), tuple(company.ticker for company in resolution.companies))

    def test_prefers_explicit_company_scope_when_the_question_is_generic(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.resolution.entities import resolve_companies

        warehouse = FixtureSqlWarehouseAdapter()

        # Act
        resolution = resolve_companies(
            "Show gross margin over the last four quarters.",
            warehouse=warehouse,
            company_scope=("nvidia",),
        )

        # Assert
        self.assertEqual("ok", resolution.status)
        self.assertEqual("company_scope_explicit", resolution.reason)
        self.assertEqual(("nvda",), tuple(company.company_id for company in resolution.companies))

    def test_returns_clarification_when_company_alias_is_ambiguous(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.resolution.entities import resolve_companies

        warehouse = FixtureSqlWarehouseAdapter()

        # Act
        resolution = resolve_companies("Show delta revenue growth.", warehouse=warehouse)

        # Assert
        self.assertEqual("clarification_required", resolution.status)
        self.assertEqual("company_resolution_ambiguous", resolution.reason)
        self.assertEqual(("DAL", "DLA"), resolution.options)

    def test_returns_clarification_when_company_is_missing(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.resolution.entities import resolve_companies

        warehouse = FixtureSqlWarehouseAdapter()

        # Act
        resolution = resolve_companies(
            "Show revenue growth over the last four quarters.",
            warehouse=warehouse,
        )

        # Assert
        self.assertEqual("clarification_required", resolution.status)
        self.assertEqual("company_resolution_missing", resolution.reason)
        self.assertEqual((), resolution.companies)


class FiscalPeriodResolutionTests(unittest.TestCase):
    def test_resolves_relative_periods_for_a_single_company_from_fiscal_period_dim(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.resolution.entities import resolve_companies
        from financial_agentic_rag.resolution.periods import resolve_periods

        warehouse = FixtureSqlWarehouseAdapter()
        companies = resolve_companies(
            "Show NVDA gross margin over the last four quarters.",
            warehouse=warehouse,
        ).companies

        # Act
        resolution = resolve_periods(
            "Show NVDA gross margin over the last four quarters.",
            companies=companies,
            warehouse=warehouse,
        )

        # Assert
        self.assertEqual("ok", resolution.status)
        self.assertEqual("single_company_relative_period", resolution.reason)
        self.assertEqual(
            ("Q4 FY2025", "Q3 FY2025", "Q2 FY2025", "Q1 FY2025"),
            resolution.period_labels,
        )

    def test_resolves_last_year_for_a_single_company_to_an_explicit_fiscal_year_label(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.resolution.entities import resolve_companies
        from financial_agentic_rag.resolution.periods import resolve_periods

        warehouse = FixtureSqlWarehouseAdapter()
        question = "Show NVDA free cash flow for the last year."
        companies = resolve_companies(question, warehouse=warehouse).companies

        # Act
        resolution = resolve_periods(
            question,
            companies=companies,
            warehouse=warehouse,
        )

        # Assert
        self.assertEqual("ok", resolution.status)
        self.assertEqual("single_company_relative_period", resolution.reason)
        self.assertEqual(("FY2025",), resolution.period_labels)

    def test_returns_clarification_when_requested_fiscal_year_history_is_unavailable(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.resolution.entities import resolve_companies
        from financial_agentic_rag.resolution.periods import resolve_periods

        warehouse = FixtureSqlWarehouseAdapter()
        question = "Show NVDA free cash flow for the last three fiscal years."
        companies = resolve_companies(question, warehouse=warehouse).companies

        # Act
        resolution = resolve_periods(
            question,
            companies=companies,
            warehouse=warehouse,
        )

        # Assert
        self.assertEqual("clarification_required", resolution.status)
        self.assertEqual("period_history_insufficient", resolution.reason)
        self.assertEqual((), resolution.period_labels)
        self.assertEqual(
            "Requested 3 fiscal years for NVDA, but only 2 fiscal years are available "
            "in fiscal_period_dim.",
            resolution.message,
        )

    def test_returns_clarification_for_multi_company_relative_periods_without_basis(self) -> None:
        # Arrange
        from financial_agentic_rag.adapters.sql_fixture import FixtureSqlWarehouseAdapter
        from financial_agentic_rag.resolution.entities import resolve_companies
        from financial_agentic_rag.resolution.periods import resolve_periods

        warehouse = FixtureSqlWarehouseAdapter()
        companies = resolve_companies(
            "Compare gross margin.",
            warehouse=warehouse,
            company_scope=("NVDA", "AMZN"),
        ).companies

        # Act
        resolution = resolve_periods(
            "Compare gross margin over the last year.",
            companies=companies,
            warehouse=warehouse,
        )

        # Assert
        self.assertEqual("clarification_required", resolution.status)
        self.assertEqual("period_requires_comparable_basis", resolution.reason)
        self.assertEqual((), resolution.period_labels)


if __name__ == "__main__":
    unittest.main()
