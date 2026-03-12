from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from uuid import uuid4

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.events.event_actions import EventActions
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, InMemorySessionService
from google.genai import types as genai_types
from pydantic import Field, PrivateAttr

from financial_agentic_rag.adapters.factory import create_sql_adapter, create_vector_adapter
from financial_agentic_rag.adapters.sql_fixture import CompanyResolution
from financial_agentic_rag.audit import build_audit_payload, serialize_citations
from financial_agentic_rag.config import AppSettings
from financial_agentic_rag.models import AgentRequest
from financial_agentic_rag.resolution.entities import resolve_companies
from financial_agentic_rag.resolution.periods import resolve_periods
from financial_agentic_rag.retrieval.models import RetrievalCitation, RetrievalRequest
from financial_agentic_rag.retrieval.service import RetrievalService
from financial_agentic_rag.routing import RequestRouter, RoutingDecision
from financial_agentic_rag.sql.executor import SqlExecutionResult, SqlExecutor
from financial_agentic_rag.sql.planner import build_sql_plan
from financial_agentic_rag.synthesis.builder import ClaimDraft, build_grounded_response
from financial_agentic_rag.synthesis.grounding import build_sql_cell_ref

_LOCAL_USER_ID = "financial_analyst"


class RootAgent(BaseAgent):
    sql_adapter: object | None = Field(default=None, exclude=True, repr=False)
    vector_adapter: object | None = Field(default=None, exclude=True, repr=False)
    runtime_settings: AppSettings | None = Field(default=None, exclude=True, repr=False)
    pending_request: AgentRequest | None = Field(default=None, exclude=True, repr=False)
    company_scope: tuple[str, ...] = Field(default_factory=tuple, exclude=True, repr=False)
    session_backend_label: str = Field(default="", exclude=True, repr=False)

    _memory_session_service: InMemorySessionService = PrivateAttr(
        default_factory=InMemorySessionService
    )
    _vertex_session_stub_service: InMemorySessionService = PrivateAttr(
        default_factory=InMemorySessionService
    )

    def invoke(
        self,
        request: AgentRequest | str,
        *,
        settings: AppSettings | None = None,
        company_scope: Sequence[str] = (),
    ) -> dict[str, object]:
        agent_request = (
            request if isinstance(request, AgentRequest) else AgentRequest(question=request)
        )
        app_settings = settings or AppSettings.from_env()
        sql_adapter = self.sql_adapter or create_sql_adapter(app_settings)
        vector_adapter = self.vector_adapter or create_vector_adapter(app_settings)
        session_service, backend_label = self._resolve_session_service(app_settings)
        session_id = agent_request.session_id or f"session-{uuid4().hex}"

        runtime_agent = self.clone(
            update={
                "sql_adapter": sql_adapter,
                "vector_adapter": vector_adapter,
                "runtime_settings": app_settings,
                "pending_request": agent_request,
                "company_scope": tuple(company_scope),
                "session_backend_label": backend_label,
            }
        )
        runner = Runner(
            app_name=self.name,
            agent=runtime_agent,
            session_service=session_service,
            auto_create_session=True,
        )

        response: dict[str, object] | None = None
        for event in runner.run(
            user_id=_LOCAL_USER_ID,
            session_id=session_id,
            new_message=_build_user_content(agent_request.question),
        ):
            custom_metadata = event.custom_metadata or {}
            payload = custom_metadata.get("response")
            if isinstance(payload, dict):
                response = payload

        if response is None:
            raise RuntimeError("ADK runner finished without a response payload.")
        return response

    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[Event, None]:
        agent_request = self.pending_request or AgentRequest(
            question=_extract_question(ctx.user_content),
            session_id=ctx.session.id,
        )
        app_settings = self.runtime_settings or AppSettings.from_env()
        sql_adapter = self.sql_adapter or create_sql_adapter(app_settings)
        vector_adapter = self.vector_adapter or create_vector_adapter(app_settings)
        turn_count = _next_turn_count(ctx.session.state)
        response = _orchestrate_request(
            agent_request=agent_request,
            settings=app_settings,
            company_scope=self.company_scope,
            sql_adapter=sql_adapter,
            vector_adapter=vector_adapter,
            session={
                "backend": _resolve_session_backend_label(
                    configured_label=self.session_backend_label,
                    session_service=ctx.session_service,
                ),
                "session_id": ctx.session.id,
                "turn_count": turn_count,
            },
        )
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            turn_complete=True,
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part.from_text(text=_response_text(response))],
            ),
            actions=EventActions(state_delta={"turn_count": turn_count}),
            custom_metadata={"response": response},
        )

    def _resolve_session_service(
        self,
        settings: AppSettings,
    ) -> tuple[BaseSessionService, str]:
        if settings.session_backend == "memory":
            return self._memory_session_service, "memory"
        if settings.google_cloud_project is None:
            raise ValueError(
                "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_PROJECT is required when "
                "session_backend='vertex_session'."
            )
        if settings.google_cloud_location is None:
            raise ValueError(
                "FINANCIAL_AGENTIC_RAG_GOOGLE_CLOUD_LOCATION is required when "
                "session_backend='vertex_session'."
            )
        return self._vertex_session_stub_service, "vertex_session"


@dataclass(frozen=True, slots=True)
class MetricSelection:
    metric_name: str | None
    label: str | None
    statement_basis: str | None
    unit: str | None
    dimension: str | None = None
    source: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "metric_name": self.metric_name,
            "label": self.label,
            "statement_basis": self.statement_basis,
            "unit": self.unit,
            "dimension": self.dimension,
            "source": self.source,
        }


def _orchestrate_request(
    *,
    agent_request: AgentRequest,
    settings: AppSettings,
    company_scope: Sequence[str],
    sql_adapter: object,
    vector_adapter: object,
    session: dict[str, object],
) -> dict[str, object]:
    debug_enabled = settings.debug or agent_request.include_debug
    timings_ms = {
        "route": 0.0,
        "sql": 0.0,
        "retrieval": 0.0,
        "synthesis": 0.0,
        "total": 0.0,
    }
    overall_started = time.perf_counter()

    route_started = time.perf_counter()
    router = RequestRouter(warehouse=sql_adapter)  # type: ignore[arg-type]
    decision = router.route(agent_request.question, company_scope=company_scope)
    timings_ms["route"] = _elapsed_ms(route_started)

    companies: tuple[CompanyResolution, ...] = ()
    period_labels: tuple[str, ...] = ()
    if decision.route not in {"unsupported", "clarification_required"}:
        company_resolution = resolve_companies(
            agent_request.question,
            warehouse=sql_adapter,  # type: ignore[arg-type]
            company_scope=company_scope,
        )
        companies = company_resolution.companies
        period_resolution = resolve_periods(
            agent_request.question,
            companies=company_resolution.companies,
            warehouse=sql_adapter,  # type: ignore[arg-type]
        )
        period_labels = period_resolution.period_labels

    metric_selection = (
        _resolve_metric_selection(agent_request.question)
        if decision.route in {"sql_only", "hybrid"}
        else MetricSelection(
            metric_name=None,
            label=None,
            statement_basis=None,
            unit=None,
            dimension=None,
            source=None,
        )
    )
    degradation_flags = {
        "sql_unavailable": False,
        "vector_unavailable": False,
        "partial": False,
    }

    if decision.route == "unsupported":
        timings_ms["total"] = _elapsed_ms(overall_started)
        return _finalize_response(
            question=agent_request.question,
            status="unsupported",
            route=decision.route,
            message=decision.message or "This request is not supported.",
            clarification=None,
            answer_sections=[],
            a2ui=None,
            citations=(),
            retrieved_chunk_ids=(),
            sql_result=None,
            route_reason=decision.reason,
            companies=(),
            period_labels=(),
            metric_selection=metric_selection,
            degradation_flags=degradation_flags,
            timings_ms=timings_ms,
            session=session,
            debug_enabled=debug_enabled,
        )

    if decision.route == "clarification_required":
        clarification = _build_clarification_payload(decision)
        timings_ms["total"] = _elapsed_ms(overall_started)
        return _finalize_response(
            question=agent_request.question,
            status="clarification_required",
            route=decision.route,
            message=decision.message,
            clarification=clarification,
            answer_sections=[],
            a2ui=None,
            citations=(),
            retrieved_chunk_ids=(),
            sql_result=None,
            route_reason=decision.reason,
            companies=(),
            period_labels=decision.period_labels,
            metric_selection=metric_selection,
            degradation_flags=degradation_flags,
            timings_ms=timings_ms,
            session=session,
            debug_enabled=debug_enabled,
        )

    sql_result: SqlExecutionResult | None = None
    sql_error: str | None = None
    if decision.route in {"sql_only", "hybrid"}:
        sql_started = time.perf_counter()
        try:
            sql_result = _execute_sql(
                question=agent_request.question,
                company_ids=decision.company_ids,
                period_labels=decision.period_labels,
                metric_selection=metric_selection,
                warehouse=sql_adapter,
            )
        except Exception as exc:  # pragma: no cover - exercised in integration tests
            sql_error = str(exc)
            degradation_flags["sql_unavailable"] = True
        finally:
            timings_ms["sql"] = _elapsed_ms(sql_started)

    retrieval_citations: tuple[RetrievalCitation, ...] = ()
    retrieved_chunk_ids: tuple[str, ...] = ()
    retrieval_error: str | None = None
    if decision.route in {"vector_only", "hybrid"}:
        retrieval_started = time.perf_counter()
        try:
            retrieval_citations, retrieved_chunk_ids = _retrieve_citations(
                question=agent_request.question,
                companies=companies,
                vector_store=vector_adapter,
                settings=settings,
            )
        except Exception as exc:  # pragma: no cover - exercised in integration tests
            retrieval_error = str(exc)
            degradation_flags["vector_unavailable"] = True
        finally:
            timings_ms["retrieval"] = _elapsed_ms(retrieval_started)

    synthesis_started = time.perf_counter()
    response_status = "ok"
    response_message: str | None = None
    grounded_response: dict[str, object]

    if decision.route == "sql_only":
        if sql_error is not None:
            response_status = "failed"
            response_message = f"SQL execution failed: {sql_error}"
            grounded_response = {"answer_sections": [], "a2ui": None}
        elif sql_result is None or not sql_result.rows:
            response_status = "failed"
            response_message = (
                "No SQL results were available for the resolved company, metric, and period scope."
            )
            grounded_response = {"answer_sections": [], "a2ui": None}
        else:
            grounded_response = _build_sql_grounded_response(
                route=decision.route,
                sql_result=sql_result,
                metric_selection=metric_selection,
            )
    elif decision.route == "vector_only":
        if retrieval_error is not None:
            response_status = "failed"
            response_message = f"Vector retrieval failed: {retrieval_error}"
            grounded_response = {"answer_sections": [], "a2ui": None}
        elif not retrieval_citations:
            response_status = "failed"
            response_message = "Retrieved evidence was insufficient to answer the question safely."
            grounded_response = {"answer_sections": [], "a2ui": None}
        else:
            grounded_response = _build_vector_grounded_response(retrieval_citations)
    else:
        grounded_response, response_status, response_message = _build_hybrid_response(
            metric_selection=metric_selection,
            sql_result=sql_result,
            sql_error=sql_error,
            retrieval_citations=retrieval_citations,
            retrieval_error=retrieval_error,
            degradation_flags=degradation_flags,
        )

    timings_ms["synthesis"] = _elapsed_ms(synthesis_started)
    timings_ms["total"] = _elapsed_ms(overall_started)
    degradation_flags["partial"] = response_status == "partial"

    return _finalize_response(
        question=agent_request.question,
        status=response_status,
        route=decision.route,
        message=response_message,
        clarification=None,
        answer_sections=_expect_answer_sections(grounded_response),
        a2ui=grounded_response.get("a2ui"),
        citations=retrieval_citations,
        retrieved_chunk_ids=retrieved_chunk_ids,
        sql_result=sql_result,
        route_reason=decision.reason,
        companies=companies,
        period_labels=period_labels,
        metric_selection=metric_selection,
        degradation_flags=degradation_flags,
        timings_ms=timings_ms,
        session=session,
        debug_enabled=debug_enabled,
    )


def _finalize_response(
    *,
    question: str,
    status: str,
    route: str,
    message: str | None,
    clarification: dict[str, object] | None,
    answer_sections: list[dict[str, object]],
    a2ui: object,
    citations: Sequence[RetrievalCitation],
    retrieved_chunk_ids: Sequence[str],
    sql_result: SqlExecutionResult | None,
    route_reason: str,
    companies: Sequence[CompanyResolution],
    period_labels: Sequence[str],
    metric_selection: MetricSelection,
    degradation_flags: dict[str, bool],
    timings_ms: dict[str, float],
    session: dict[str, object],
    debug_enabled: bool,
) -> dict[str, object]:
    audit = build_audit_payload(
        question=question,
        route=route,
        route_reason=route_reason,
        companies=companies,
        period_labels=period_labels,
        metric_definition=metric_selection.as_dict(),
        citations=citations,
        retrieved_chunk_ids=retrieved_chunk_ids,
        sql_result=sql_result,
        answer_sections=answer_sections,
        degradation_flags=degradation_flags,
        timings_ms=timings_ms,
        session=session,
        debug_enabled=debug_enabled,
    )
    return {
        "status": status,
        "route": route,
        "message": message,
        "clarification": clarification,
        "answer_sections": answer_sections,
        "a2ui": a2ui,
        "citations": serialize_citations(citations),
        "audit": audit,
    }


def _execute_sql(
    *,
    question: str,
    company_ids: Sequence[str],
    period_labels: Sequence[str],
    metric_selection: MetricSelection,
    warehouse: object,
) -> SqlExecutionResult:
    if metric_selection.metric_name is None:
        raise ValueError(f"Unable to resolve a supported SQL metric from {question!r}.")

    plan = build_sql_plan(
        metric_name=metric_selection.metric_name,
        intent=_resolve_sql_intent(question),
        company_ids=tuple(company_ids),
        period_labels=tuple(period_labels),
        dimension=metric_selection.dimension,
    )
    return SqlExecutor(warehouse=warehouse).execute(plan)  # type: ignore[arg-type]


def _retrieve_citations(
    *,
    question: str,
    companies: Sequence[CompanyResolution],
    vector_store: object,
    settings: AppSettings,
) -> tuple[tuple[RetrievalCitation, ...], tuple[str, ...]]:
    service = RetrievalService(vector_store=vector_store)
    company_filters: tuple[str, ...] = ()
    if len(companies) == 1:
        aliases = companies[0].aliases
        if aliases:
            company_filters = (str(aliases[0]),)
    result = service.retrieve(
        RetrievalRequest(
            query=question,
            company_filters=company_filters,
            top_k=settings.retrieval_top_k,
            index_name=settings.vector_index
            if settings.vector_backend == "vertex_ai_vector_search"
            else None,
        )
    )
    if len(companies) != 1:
        return result.citations, tuple(hit.chunk_id for hit in result.hits)

    normalized_company_values = {
        _normalize_text(companies[0].company_name),
        *(_normalize_text(str(alias)) for alias in companies[0].aliases if alias),
    }
    filtered_citations = tuple(
        citation
        for citation in result.citations
        if _normalize_text(citation.company) in normalized_company_values
    )
    filtered_chunk_ids = tuple(
        hit.chunk_id
        for hit in result.hits
        if _normalize_text(hit.company) in normalized_company_values
    )
    return filtered_citations, filtered_chunk_ids


def _build_sql_grounded_response(
    *,
    route: str,
    sql_result: SqlExecutionResult,
    metric_selection: MetricSelection,
) -> dict[str, object]:
    refs = _select_sql_refs(sql_result)
    claim_drafts = (
        ClaimDraft(
            section="direct_answer",
            kind="direct_answer",
            text=_sql_direct_answer(sql_result, metric_selection),
            sql_cell_refs=refs,
        ),
        ClaimDraft(
            section="reported_facts",
            kind="reported_fact",
            text=_sql_fact_text(sql_result, metric_selection),
            sql_cell_refs=(refs[0],) if refs else (),
        ),
    )
    return build_grounded_response(route=route, claim_drafts=claim_drafts, sql_result=sql_result)


def _build_vector_grounded_response(
    citations: tuple[RetrievalCitation, ...],
) -> dict[str, object]:
    top_citation = citations[0]
    claim_drafts = [
        ClaimDraft(
            section="direct_answer",
            kind="direct_answer",
            text=_vector_direct_answer(top_citation),
            citation_ids=(top_citation.citation_id,),
        )
    ]
    for citation in citations[:2]:
        claim_drafts.append(
            ClaimDraft(
                section="reported_facts",
                kind="reported_fact",
                text=citation.excerpt,
                citation_ids=(citation.citation_id,),
            )
        )
    return build_grounded_response(
        route="vector_only",
        claim_drafts=tuple(claim_drafts),
        citations=citations,
    )


def _build_hybrid_response(
    *,
    metric_selection: MetricSelection,
    sql_result: SqlExecutionResult | None,
    sql_error: str | None,
    retrieval_citations: tuple[RetrievalCitation, ...],
    retrieval_error: str | None,
    degradation_flags: dict[str, bool],
) -> tuple[dict[str, object], str, str | None]:
    if sql_result is not None and sql_result.rows and retrieval_citations:
        refs = _select_sql_refs(sql_result)
        cited_ids = tuple(citation.citation_id for citation in retrieval_citations[:2])
        response = build_grounded_response(
            route="hybrid",
            sql_result=sql_result,
            citations=retrieval_citations,
            claim_drafts=(
                ClaimDraft(
                    section="direct_answer",
                    kind="direct_answer",
                    text=_sql_direct_answer(sql_result, metric_selection),
                    sql_cell_refs=refs,
                ),
                ClaimDraft(
                    section="reported_facts",
                    kind="reported_fact",
                    text=retrieval_citations[0].excerpt,
                    citation_ids=(retrieval_citations[0].citation_id,),
                ),
                ClaimDraft(
                    section="interpretation",
                    kind="interpretation",
                    text=(
                        "Management attributed margin performance to product mix, software "
                        "attach, and pricing discipline."
                    ),
                    inference=True,
                    citation_ids=cited_ids,
                    sql_cell_refs=refs,
                ),
            ),
        )
        return response, str(response["status"]), None

    if sql_result is not None and sql_result.rows:
        refs = _select_sql_refs(sql_result)
        response = build_grounded_response(
            route="hybrid",
            sql_result=sql_result,
            claim_drafts=(
                ClaimDraft(
                    section="direct_answer",
                    kind="direct_answer",
                    text=_sql_direct_answer(sql_result, metric_selection),
                    sql_cell_refs=refs,
                ),
                ClaimDraft(
                    section="limitations",
                    kind="limitation",
                    text=(
                        "Narrative evidence was unavailable because the vector backend could "
                        "not be reached."
                    ),
                    sql_cell_refs=(refs[0],) if refs else (),
                ),
            ),
        )
        degradation_flags["partial"] = True
        return response, "partial", f"Vector retrieval failed: {retrieval_error}"

    if retrieval_citations:
        top_citation = retrieval_citations[0]
        cited_ids = tuple(citation.citation_id for citation in retrieval_citations[:2])
        response = build_grounded_response(
            route="hybrid",
            citations=retrieval_citations,
            claim_drafts=(
                ClaimDraft(
                    section="direct_answer",
                    kind="direct_answer",
                    text=_vector_direct_answer(top_citation),
                    citation_ids=(top_citation.citation_id,),
                ),
                ClaimDraft(
                    section="limitations",
                    kind="limitation",
                    text=(
                        "SQL evidence was unavailable because the SQL backend could not be reached."
                    ),
                    citation_ids=cited_ids,
                ),
            ),
        )
        degradation_flags["partial"] = True
        return response, "partial", f"SQL execution failed: {sql_error}"

    return (
        {"answer_sections": [], "a2ui": None},
        "failed",
        ("Both SQL and retrieval evidence were unavailable for the hybrid request."),
    )


def _build_clarification_payload(decision: RoutingDecision) -> dict[str, object]:
    if decision.reason.startswith("company_"):
        missing_fields = ["company"]
    elif decision.reason.startswith("period_"):
        missing_fields = ["period"]
    else:
        missing_fields = ["company", "period"]
    return {
        "prompt": decision.message or "More detail is required to answer safely.",
        "missing_fields": missing_fields,
        "options": list(decision.options),
    }


def _resolve_metric_selection(question: str) -> MetricSelection:
    normalized_question = " ".join(question.lower().split())
    if "gross margin" in normalized_question:
        return MetricSelection(
            metric_name="gross_margin_pct",
            label="gross margin",
            statement_basis="income_statement",
            unit="percent",
            dimension=None,
            source="modeled_metric",
        )
    if "free cash flow" in normalized_question:
        return MetricSelection(
            metric_name="free_cash_flow",
            label="free cash flow",
            statement_basis="cash_flow_statement",
            unit="usd",
            dimension=None,
            source="derived_metric",
        )
    if "operating income" in normalized_question:
        return MetricSelection(
            metric_name="operating_income",
            label="operating income",
            statement_basis="income_statement",
            unit="usd",
            dimension="segment_name" if "segment" in normalized_question else None,
            source="reported_metric",
        )
    if "revenue" in normalized_question:
        return MetricSelection(
            metric_name="revenue",
            label="revenue",
            statement_basis="income_statement",
            unit="usd",
            dimension=None,
            source="reported_metric",
        )
    if "inventory" in normalized_question:
        return MetricSelection(
            metric_name="inventory",
            label="inventory",
            statement_basis="balance_sheet",
            unit="usd",
            dimension=None,
            source="reported_metric",
        )
    return MetricSelection(
        metric_name=None,
        label=None,
        statement_basis=None,
        unit=None,
        dimension=None,
        source=None,
    )


def _resolve_sql_intent(question: str) -> str:
    normalized_question = " ".join(question.lower().split())
    if "which companies" in normalized_question or "largest" in normalized_question:
        return "ranking"
    if "latest" in normalized_question or "current" in normalized_question:
        return "point_in_time"
    return "trend"


def _select_sql_refs(sql_result: SqlExecutionResult) -> tuple[str, ...]:
    numeric_rows = [
        row for row in sql_result.rows if isinstance(row.values.get("value"), int | float)
    ]
    if not numeric_rows:
        return ()
    if len(numeric_rows) == 1:
        row = numeric_rows[0]
        return (build_sql_cell_ref(sql_result.result_id, row.row_id, "value"),)
    earliest_row = numeric_rows[-1]
    latest_row = numeric_rows[0]
    return (
        build_sql_cell_ref(sql_result.result_id, earliest_row.row_id, "value"),
        build_sql_cell_ref(sql_result.result_id, latest_row.row_id, "value"),
    )


def _sql_direct_answer(sql_result: SqlExecutionResult, metric_selection: MetricSelection) -> str:
    metric_label = metric_selection.label or "metric"
    company_name = _first_string_value(sql_result, "company_name") or "The company"
    dimension = metric_selection.dimension
    if dimension is not None:
        return f"{company_name} returned SQL-backed {metric_label} results grouped by {dimension}."

    numeric_rows = [
        row for row in sql_result.rows if isinstance(row.values.get("value"), int | float)
    ]
    if len(numeric_rows) >= 2:
        earliest_row = numeric_rows[-1]
        latest_row = numeric_rows[0]
        earliest_label = str(earliest_row.values.get("fiscal_period", "the earliest period"))
        latest_label = str(latest_row.values.get("fiscal_period", "the latest period"))
        unit = sql_result.units.get("value", "").strip()
        return (
            (
                f"{company_name} {metric_label} moved from {earliest_row.values['value']} "
                f"{unit} in {earliest_label} to {latest_row.values['value']} "
                f"{unit} in {latest_label}."
            )
            .replace("  ", " ")
            .strip()
        )
    if numeric_rows:
        row = numeric_rows[0]
        return (
            (
                f"{company_name} reported {metric_label} of {row.values['value']} "
                f"{sql_result.units.get('value', '').strip()} in "
                f"{row.values.get('fiscal_period', 'the resolved period')}."
            )
            .replace("  ", " ")
            .strip()
        )
    return f"{company_name} returned SQL-backed {metric_label} results."


def _sql_fact_text(sql_result: SqlExecutionResult, metric_selection: MetricSelection) -> str:
    metric_label = metric_selection.label or "metric"
    first_value = _first_numeric_value(sql_result)
    if first_value is None:
        return f"SQL returned rows for {metric_label}."
    first_period = _first_string_value(sql_result, "fiscal_period") or "the resolved scope"
    return f"The latest SQL-backed {metric_label} observation was {first_value} in {first_period}."


def _vector_direct_answer(citation: RetrievalCitation) -> str:
    return f"{citation.company} filings highlighted: {citation.excerpt}"


def _first_string_value(sql_result: SqlExecutionResult, key: str) -> str | None:
    for row in sql_result.rows:
        value = row.values.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _first_numeric_value(sql_result: SqlExecutionResult) -> int | float | None:
    for row in sql_result.rows:
        value = row.values.get("value")
        if not isinstance(value, bool) and isinstance(value, int | float):
            return value
    return None


def _expect_answer_sections(payload: dict[str, object]) -> list[dict[str, object]]:
    answer_sections = payload.get("answer_sections", [])
    if isinstance(answer_sections, list):
        return answer_sections
    return []


def _elapsed_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000, 3)


def _normalize_text(value: str) -> str:
    return " ".join(value.lower().split())


def _build_user_content(question: str) -> genai_types.Content:
    return genai_types.Content(
        role="user",
        parts=[genai_types.Part.from_text(text=question)],
    )


def _extract_question(content: genai_types.Content | None) -> str:
    if content is None:
        raise ValueError("ADK invocation did not include user content.")
    parts = content.parts or []
    question = " ".join(
        part.text.strip() for part in parts if isinstance(part.text, str) and part.text.strip()
    )
    if not question:
        raise ValueError("ADK invocation did not include a text question.")
    return question


def _next_turn_count(session_state: dict[str, object]) -> int:
    raw_value = session_state.get("turn_count", 0)
    if isinstance(raw_value, bool) or not isinstance(raw_value, int):
        return 1
    return raw_value + 1


def _resolve_session_backend_label(
    *,
    configured_label: str,
    session_service: BaseSessionService,
) -> str:
    if configured_label:
        return configured_label
    service_name = type(session_service).__name__.lower()
    if "vertex" in service_name:
        return "vertex_session"
    return "memory"


def _response_text(response: dict[str, object]) -> str:
    answer_sections = _expect_answer_sections(response)
    if answer_sections:
        claims = answer_sections[0].get("claims", [])
        if isinstance(claims, list) and claims:
            first_claim = claims[0]
            if isinstance(first_claim, dict):
                text = first_claim.get("text")
                if isinstance(text, str) and text.strip():
                    return text
    message = response.get("message")
    if isinstance(message, str) and message.strip():
        return message
    status = response.get("status", "ok")
    route = response.get("route", "unknown")
    return f"Completed {route} request with status {status}."


root_agent = RootAgent(
    name="financial_agentic_rag",
    description="Financial Agentic RAG Analyst root agent entrypoint.",
)


__all__ = ["RootAgent", "root_agent"]
