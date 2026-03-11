from __future__ import annotations

import unittest
from datetime import date

from financial_agentic_rag.contracts import (
    ALLOWED_ROUTES,
    ALLOWED_STATUSES,
    FILINGS_CONTRACT,
    FILINGS_CONTRACT_ID,
    FINANCE_CONTRACT,
    FINANCE_CONTRACT_ID,
)
from financial_agentic_rag.models import (
    AgentRequest,
    AgentResponse,
    AnswerClaim,
    AnswerSection,
    AuditPayload,
    BarChartPayload,
    BarChartSeries,
    Citation,
    ClaimGrounding,
    ClarificationPayload,
    KpiCardPayload,
    LineChartPayload,
    LineChartSeries,
    SeriesPoint,
    SqlEvidence,
    TableColumn,
    TablePayload,
)


def build_citation(*, chunk_id: str = "chunk-001") -> Citation:
    return Citation(
        company="NVIDIA",
        filing_type="10-Q",
        filing_date=date(2025, 11, 20),
        fiscal_period="Q3 FY2026",
        section_name="Management's Discussion and Analysis",
        excerpt="Gross margin improved due to product mix and data center demand.",
        source_uri="gs://filings/nvda/2025-q3-mdna",
        chunk_id=chunk_id,
    )


def build_sql_evidence(
    *,
    query_id: str = "sql-001",
    columns: tuple[str, ...] = ("fiscal_quarter", "gross_margin_pct"),
    rows: tuple[dict[str, object], ...] | None = None,
) -> SqlEvidence:
    evidence_rows = rows or (
        {"fiscal_quarter": "Q2 FY2026", "gross_margin_pct": 0.763},
        {"fiscal_quarter": "Q3 FY2026", "gross_margin_pct": 0.784},
    )
    return SqlEvidence(
        query_id=query_id,
        sql=(
            "SELECT fiscal_quarter, gross_margin_pct "
            "FROM financials WHERE company = 'NVDA' ORDER BY fiscal_quarter"
        ),
        columns=columns,
        rows=evidence_rows,
        units={"gross_margin_pct": "percent"},
        statement_basis="income_statement",
        metric_name="gross_margin_pct",
    )


def build_grounding() -> ClaimGrounding:
    return ClaimGrounding(
        citations=(build_citation(),),
        sql_evidence=(build_sql_evidence(),),
    )


def build_clarification() -> ClarificationPayload:
    return ClarificationPayload(
        prompt="Which Microsoft entity should I analyze?",
        missing_fields=("company",),
        options=("MSFT", "Microsoft Corp."),
    )


class ContractSurfaceTests(unittest.TestCase):
    def test_allowed_statuses_are_pinned(self) -> None:
        # Arrange
        expected_statuses = {
            "ok",
            "partial",
            "clarification_required",
            "unsupported",
            "failed",
        }

        # Act
        actual_statuses = set(ALLOWED_STATUSES)

        # Assert
        self.assertEqual(expected_statuses, actual_statuses)

    def test_allowed_routes_are_pinned(self) -> None:
        # Arrange
        expected_routes = {
            "vector_only",
            "sql_only",
            "hybrid",
            "clarification_required",
            "unsupported",
        }

        # Act
        actual_routes = set(ALLOWED_ROUTES)

        # Assert
        self.assertEqual(expected_routes, actual_routes)

    def test_logical_contract_required_fields_are_pinned(self) -> None:
        # Arrange
        expected_finance_fields = (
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
        )
        expected_filings_fields = (
            "company",
            "filing_type",
            "filing_date",
            "fiscal_period",
            "section_name",
            "source_uri",
            "chunk_id",
            "excerpt",
        )

        # Act
        finance_fields = FINANCE_CONTRACT.required_fields
        filings_fields = FILINGS_CONTRACT.required_fields

        # Assert
        self.assertEqual(FINANCE_CONTRACT_ID, FINANCE_CONTRACT.contract_id)
        self.assertEqual(expected_finance_fields, finance_fields)
        self.assertEqual(FILINGS_CONTRACT_ID, FILINGS_CONTRACT.contract_id)
        self.assertEqual(expected_filings_fields, filings_fields)

    def test_agent_response_accepts_each_allowed_status(self) -> None:
        # Arrange
        responses = {
            "ok": AgentResponse(status="ok", route="sql_only"),
            "partial": AgentResponse(status="partial", route="sql_only"),
            "unsupported": AgentResponse(status="unsupported", route="unsupported"),
            "failed": AgentResponse(status="failed", route="sql_only"),
            "clarification_required": AgentResponse(
                status="clarification_required",
                route="clarification_required",
                clarification=build_clarification(),
            ),
        }

        # Act
        actual_statuses = {status: response.status for status, response in responses.items()}

        # Assert
        self.assertEqual(set(ALLOWED_STATUSES), set(actual_statuses.values()))

    def test_agent_response_accepts_each_allowed_route(self) -> None:
        # Arrange
        responses = {
            "vector_only": AgentResponse(status="ok", route="vector_only"),
            "sql_only": AgentResponse(status="ok", route="sql_only"),
            "hybrid": AgentResponse(status="ok", route="hybrid"),
            "unsupported": AgentResponse(status="unsupported", route="unsupported"),
            "clarification_required": AgentResponse(
                status="clarification_required",
                route="clarification_required",
                clarification=build_clarification(),
            ),
        }

        # Act
        actual_routes = {route: response.route for route, response in responses.items()}

        # Assert
        self.assertEqual(set(ALLOWED_ROUTES), set(actual_routes.values()))

    def test_agent_response_rejects_invalid_status(self) -> None:
        # Arrange
        invalid_status = "pending_review"

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "status"):
            AgentResponse(status=invalid_status, route="sql_only")

    def test_agent_response_rejects_invalid_route(self) -> None:
        # Arrange
        invalid_route = "sql_and_vector"

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "route"):
            AgentResponse(status="ok", route=invalid_route)


class AgentRequestAndAuditContractTests(unittest.TestCase):
    def test_agent_request_defaults_to_stable_contracts(self) -> None:
        # Arrange
        question = "Show Apple free cash flow for the last three fiscal years."

        # Act
        request = AgentRequest(question=question)

        # Assert
        self.assertEqual(FINANCE_CONTRACT_ID, request.finance_contract)
        self.assertEqual(FILINGS_CONTRACT_ID, request.filings_contract)
        self.assertFalse(request.include_debug)

    def test_agent_request_rejects_unpinned_contracts(self) -> None:
        # Arrange
        question = "Show Apple free cash flow for the last three fiscal years."

        # Act / Assert
        with self.subTest("finance_contract"):
            with self.assertRaisesRegex(ValueError, "finance_contract"):
                AgentRequest(question=question, finance_contract="finance_v2")

        with self.subTest("filings_contract"):
            with self.assertRaisesRegex(ValueError, "filings_contract"):
                AgentRequest(question=question, filings_contract="filings_v2")

    def test_audit_payload_rejects_unpinned_contracts(self) -> None:
        # Arrange
        route = "hybrid"

        # Act / Assert
        with self.subTest("finance_contract"):
            with self.assertRaisesRegex(ValueError, "finance_contract"):
                AuditPayload(route=route, finance_contract="finance_v2")

        with self.subTest("filings_contract"):
            with self.assertRaisesRegex(ValueError, "filings_contract"):
                AuditPayload(route=route, filings_contract="filings_v2")


class AnswerModelValidationTests(unittest.TestCase):
    def test_citation_rejects_blank_excerpt(self) -> None:
        # Arrange
        citation = {
            "company": "NVIDIA",
            "filing_type": "10-Q",
            "filing_date": date(2025, 11, 20),
            "fiscal_period": "Q3 FY2026",
            "section_name": "Management's Discussion and Analysis",
            "excerpt": " ",
            "source_uri": "gs://filings/nvda/2025-q3-mdna",
            "chunk_id": "chunk-001",
        }

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "excerpt"):
            Citation(**citation)

    def test_claim_grounding_requires_at_least_one_evidence_source(self) -> None:
        # Arrange
        empty_citations: tuple[Citation, ...] = ()
        empty_sql_evidence: tuple[SqlEvidence, ...] = ()

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "grounding"):
            ClaimGrounding(citations=empty_citations, sql_evidence=empty_sql_evidence)

    def test_answer_claim_rejects_invalid_claim_type(self) -> None:
        # Arrange
        grounding = ClaimGrounding(citations=(build_citation(),))

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "claim_type"):
            AnswerClaim(
                text="Gross margin expanded to 78.4% in Q3 FY2026.",
                claim_type="forecast",
                grounding=grounding,
            )

    def test_answer_section_rejects_blank_body(self) -> None:
        # Arrange
        title = "Direct answer"

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "body"):
            AnswerSection(title=title, body=" ")

    def test_clarification_payload_requires_missing_fields(self) -> None:
        # Arrange
        prompt = "Which Microsoft entity should I analyze?"

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "missing_fields"):
            ClarificationPayload(prompt=prompt, missing_fields=())

    def test_clarification_response_requires_payload(self) -> None:
        # Arrange
        clarification = build_clarification()

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "clarification"):
            AgentResponse(status="clarification_required", route="clarification_required")

        response = AgentResponse(
            status="clarification_required",
            route="clarification_required",
            clarification=clarification,
        )

        self.assertEqual(clarification, response.clarification)

    def test_clarification_response_rejects_mismatched_status_and_route(self) -> None:
        # Arrange
        clarification = build_clarification()
        mismatched_responses = (
            {
                "status": "clarification_required",
                "route": "sql_only",
                "clarification": clarification,
            },
            {
                "status": "ok",
                "route": "clarification_required",
                "clarification": clarification,
            },
        )

        # Act / Assert
        for response in mismatched_responses:
            with self.subTest(response=response):
                with self.assertRaisesRegex(ValueError, "status and route must both"):
                    AgentResponse(**response)


class EvidenceAndPayloadValidationTests(unittest.TestCase):
    def test_sql_evidence_rejects_row_key_mismatch(self) -> None:
        # Arrange
        mismatched_rows = (
            {"fiscal_quarter": "Q2 FY2026", "gross_margin_pct": 0.763},
            {"fiscal_quarter": "Q3 FY2026", "gross_margin": 0.784},
        )

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "rows must contain the same keys"):
            build_sql_evidence(rows=mismatched_rows)

    def test_table_payload_rejects_row_key_mismatch(self) -> None:
        # Arrange
        columns = (
            TableColumn(key="fiscal_quarter", label="Fiscal quarter"),
            TableColumn(key="gross_margin_pct", label="Gross margin", unit="percent"),
        )
        rows = (
            {"fiscal_quarter": "Q2 FY2026", "gross_margin_pct": 0.763},
            {"fiscal_quarter": "Q3 FY2026", "gross_margin": 0.784},
        )

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "rows must contain the same keys"):
            TablePayload(
                title="NVIDIA gross margin detail",
                sql_query_id="sql-001",
                columns=columns,
                rows=rows,
            )

    def test_kpi_card_payload_sets_stable_kind(self) -> None:
        # Arrange
        payload = KpiCardPayload(
            title="NVIDIA gross margin",
            sql_query_id="sql-001",
            metric="gross_margin_pct",
            value=0.784,
            unit="percent",
            period_label="Q3 FY2026",
        )

        # Act
        payload_kind = payload.kind

        # Assert
        self.assertEqual("kpi_card", payload_kind)

    def test_series_point_accepts_zero_and_negative_values(self) -> None:
        # Arrange
        zero_point = {"label": "FY2025", "value": 0}
        negative_point = {"label": "FY2026", "value": -125.4}

        # Act
        actual_zero_point = SeriesPoint(**zero_point)
        actual_negative_point = SeriesPoint(**negative_point)

        # Assert
        self.assertEqual(0, actual_zero_point.value)
        self.assertEqual(-125.4, actual_negative_point.value)

    def test_series_point_rejects_blank_label(self) -> None:
        # Arrange
        point = {"label": " ", "value": 15.0}

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "label"):
            SeriesPoint(**point)

    def test_line_chart_series_accepts_negative_financial_points(self) -> None:
        # Arrange
        line_series = {
            "name": "Free cash flow",
            "points": (
                SeriesPoint(label="FY2025", value=0),
                SeriesPoint(label="FY2026", value=-125.4),
            ),
        }

        # Act
        actual_series = LineChartSeries(**line_series)

        # Assert
        self.assertEqual("Free cash flow", actual_series.name)
        self.assertEqual((0, -125.4), tuple(point.value for point in actual_series.points))

    def test_line_chart_series_rejects_empty_points(self) -> None:
        # Arrange
        line_series = {"name": "Revenue", "points": ()}

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "points"):
            LineChartSeries(**line_series)

    def test_bar_chart_series_accepts_zero_and_negative_values(self) -> None:
        # Arrange
        bar_series = {
            "name": "Operating margin delta",
            "values": (
                SeriesPoint(label="North America", value=0),
                SeriesPoint(label="International", value=-3.2),
            ),
        }

        # Act
        actual_series = BarChartSeries(**bar_series)

        # Assert
        self.assertEqual("Operating margin delta", actual_series.name)
        self.assertEqual((0, -3.2), tuple(point.value for point in actual_series.values))

    def test_bar_chart_series_rejects_empty_values(self) -> None:
        # Arrange
        bar_series = {"name": "Operating margin", "values": ()}

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "values"):
            BarChartSeries(**bar_series)

    def test_table_column_rejects_blank_contract_fields(self) -> None:
        # Arrange
        invalid_columns = (
            ("key", {"key": " ", "label": "Gross margin", "unit": "percent"}),
            ("label", {"key": "gross_margin_pct", "label": " ", "unit": "percent"}),
            ("unit", {"key": "gross_margin_pct", "label": "Gross margin", "unit": " "}),
        )

        # Act / Assert
        for field_name, column in invalid_columns:
            with self.subTest(field_name=field_name):
                with self.assertRaisesRegex(ValueError, field_name):
                    TableColumn(**column)

    def test_kpi_card_payload_accepts_zero_and_negative_values(self) -> None:
        # Arrange
        zero_metric = {
            "title": "Net debt",
            "sql_query_id": "sql-002",
            "metric": "net_debt_usd",
            "value": 0,
            "unit": "usd",
            "period_label": "FY2025",
        }
        negative_metric = {
            "title": "Free cash flow",
            "sql_query_id": "sql-003",
            "metric": "free_cash_flow_usd",
            "value": -42500000,
            "unit": "usd",
            "period_label": "FY2026",
        }

        # Act
        actual_zero_metric = KpiCardPayload(**zero_metric)
        actual_negative_metric = KpiCardPayload(**negative_metric)

        # Assert
        self.assertEqual(0, actual_zero_metric.value)
        self.assertEqual(-42500000, actual_negative_metric.value)

    def test_kpi_card_payload_rejects_blank_metric(self) -> None:
        # Arrange
        payload = {
            "title": "Free cash flow",
            "sql_query_id": "sql-003",
            "metric": " ",
            "value": -42500000,
            "unit": "usd",
            "period_label": "FY2026",
        }

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "metric"):
            KpiCardPayload(**payload)

    def test_line_chart_payload_requires_series(self) -> None:
        # Arrange
        empty_series: tuple[LineChartSeries, ...] = ()

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "series"):
            LineChartPayload(
                title="NVIDIA gross margin trend",
                sql_query_id="sql-001",
                x_axis="Fiscal quarter",
                y_axis="Gross margin",
                unit="percent",
                series=empty_series,
            )

    def test_bar_chart_payload_requires_series(self) -> None:
        # Arrange
        empty_series: tuple[BarChartSeries, ...] = ()

        # Act / Assert
        with self.assertRaisesRegex(ValueError, "series"):
            BarChartPayload(
                title="NVIDIA gross margin by quarter",
                sql_query_id="sql-001",
                category_axis="Fiscal quarter",
                value_axis="Gross margin",
                unit="percent",
                series=empty_series,
            )

    def test_agent_response_preserves_hybrid_provenance_links(self) -> None:
        # Arrange
        sql_evidence = build_sql_evidence()
        claim = AnswerClaim(
            text="Gross margin expanded to 78.4% in Q3 FY2026.",
            claim_type="derived",
            grounding=build_grounding(),
        )
        section = AnswerSection(
            title="Direct answer",
            body="Gross margin expanded over the last two reported quarters.",
            claims=(claim,),
        )
        kpi_card = KpiCardPayload(
            title="NVIDIA gross margin",
            sql_query_id="sql-001",
            metric="gross_margin_pct",
            value=0.784,
            unit="percent",
            period_label="Q3 FY2026",
        )
        line_chart = LineChartPayload(
            title="NVIDIA gross margin trend",
            sql_query_id="sql-001",
            x_axis="Fiscal quarter",
            y_axis="Gross margin",
            unit="percent",
            series=(
                LineChartSeries(
                    name="Gross margin",
                    points=(
                        SeriesPoint(label="Q2 FY2026", value=0.763),
                        SeriesPoint(label="Q3 FY2026", value=0.784),
                    ),
                ),
            ),
        )
        table = TablePayload(
            title="NVIDIA gross margin detail",
            sql_query_id="sql-001",
            columns=(
                TableColumn(key="fiscal_quarter", label="Fiscal quarter"),
                TableColumn(key="gross_margin_pct", label="Gross margin", unit="percent"),
            ),
            rows=sql_evidence.rows,
        )
        comparison_chart = BarChartPayload(
            title="NVIDIA gross margin by quarter",
            sql_query_id="sql-001",
            category_axis="Fiscal quarter",
            value_axis="Gross margin",
            unit="percent",
            series=(
                BarChartSeries(
                    name="Gross margin",
                    values=(
                        SeriesPoint(label="Q2 FY2026", value=0.763),
                        SeriesPoint(label="Q3 FY2026", value=0.784),
                    ),
                ),
            ),
        )
        response = AgentResponse(
            status="ok",
            route="hybrid",
            sections=(section,),
            ui_payloads=(kpi_card, line_chart, table, comparison_chart),
            audit=AuditPayload(
                route="hybrid",
                finance_contract=FINANCE_CONTRACT_ID,
                filings_contract=FILINGS_CONTRACT_ID,
                debug_enabled=True,
                sql_evidence=(sql_evidence,),
                citation_ids=("chunk-001",),
            ),
        )

        # Act
        ui_query_ids = {payload.sql_query_id for payload in response.ui_payloads}
        citation_ids = {
            grounded_citation.chunk_id
            for answer_section in response.sections
            for answer_claim in answer_section.claims
            for grounded_citation in answer_claim.grounding.citations
        }
        payload_kinds = {payload.kind for payload in response.ui_payloads}

        # Assert
        self.assertEqual({"sql-001"}, ui_query_ids)
        self.assertEqual({"chunk-001"}, citation_ids)
        self.assertEqual({"kpi_card", "line_chart", "table", "bar_chart"}, payload_kinds)
        self.assertEqual(("chunk-001",), response.audit.citation_ids)


if __name__ == "__main__":
    unittest.main()
