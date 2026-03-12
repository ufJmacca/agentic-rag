from __future__ import annotations

import hashlib
from dataclasses import dataclass

from sqlglot import exp, parse
from sqlglot.errors import ParseError

ALLOWED_SCHEMA = "finance_v1"
ALLOWED_TABLES = frozenset({"finance_facts", "fiscal_period_dim"})
FORBIDDEN_SQL_NODES = (
    exp.Alter,
    exp.Command,
    exp.Commit,
    exp.Create,
    exp.Delete,
    exp.Drop,
    exp.Grant,
    exp.Insert,
    exp.Merge,
    exp.Pragma,
    exp.Rollback,
    exp.Transaction,
    exp.TruncateTable,
    exp.Update,
    exp.Use,
)


@dataclass(frozen=True, slots=True)
class SqlValidationContext:
    intent: str
    require_company_constraint: bool = False
    require_period_constraint: bool = False
    allowed_schema: str = ALLOWED_SCHEMA
    allowed_tables: tuple[str, ...] = tuple(sorted(ALLOWED_TABLES))


@dataclass(frozen=True, slots=True)
class ValidatedSql:
    sql: str
    normalized_sql: str
    query_hash: str


def validate_sql(statement: str, *, context: SqlValidationContext | None = None) -> ValidatedSql:
    validation_context = context or SqlValidationContext(intent="ad_hoc")
    try:
        parsed_statements = parse(statement)
    except ParseError as exc:
        raise ValueError(f"SQL must parse cleanly: {exc}.") from exc

    if len(parsed_statements) != 1:
        raise ValueError("SQL must be a single statement.")

    parsed_statement = parsed_statements[0]
    if not isinstance(parsed_statement, exp.Select):
        raise ValueError("SQL must be a read-only SELECT statement.")

    _validate_read_only_structure(parsed_statement)
    _validate_table_allowlist(parsed_statement, validation_context)
    _validate_joins(parsed_statement)
    _validate_constraints(parsed_statement, validation_context)

    normalized_sql = parsed_statement.sql(pretty=False)
    query_hash = hashlib.sha256(normalized_sql.encode("utf-8")).hexdigest()
    return ValidatedSql(sql=statement, normalized_sql=normalized_sql, query_hash=query_hash)


def _validate_read_only_structure(statement: exp.Select) -> None:
    for node in statement.walk():
        if isinstance(node, FORBIDDEN_SQL_NODES):
            raise ValueError("SQL must be a read-only SELECT statement.")


def _validate_table_allowlist(statement: exp.Select, context: SqlValidationContext) -> None:
    cte_names = {
        cte.alias_or_name.lower()
        for cte in statement.find_all(exp.CTE)
        if cte.alias_or_name
    }
    allowed_tables = {table.lower() for table in context.allowed_tables}

    for table in statement.find_all(exp.Table):
        table_name = table.name.lower()
        if table_name in cte_names:
            continue

        table_schema = "" if table.db is None else table.db.lower()
        if table_schema != context.allowed_schema or table_name not in allowed_tables:
            raise ValueError("SQL must reference only allowlisted finance_v1 tables.")


def _validate_joins(statement: exp.Select) -> None:
    for join in statement.find_all(exp.Join):
        join_kind = join.args.get("kind")
        if isinstance(join_kind, str) and join_kind.upper() == "CROSS":
            raise ValueError("SQL contains an unsafe join.")

        on_expression = join.args.get("on")
        using_expression = join.args.get("using")
        if on_expression is None and using_expression is None:
            raise ValueError("SQL contains an unsafe join.")

        if on_expression is not None:
            qualifiers = {
                column.table.lower()
                for column in on_expression.find_all(exp.Column)
                if column.table
            }
            if len(qualifiers) < 2:
                raise ValueError("SQL contains an unsafe join.")


def _validate_constraints(statement: exp.Select, context: SqlValidationContext) -> None:
    if context.require_company_constraint and not _has_filter_on_column(statement, "company_id"):
        raise ValueError("SQL is missing a required company constraint.")

    if context.require_period_constraint and not _has_filter_on_column(statement, "fiscal_period"):
        raise ValueError("SQL is missing a required period constraint.")


def _has_filter_on_column(statement: exp.Select, column_name: str) -> bool:
    supported_predicates = (exp.EQ, exp.In, exp.Between)
    for where_clause in statement.find_all(exp.Where):
        for predicate in where_clause.this.find_all(supported_predicates):
            column_names = {column.name.lower() for column in predicate.find_all(exp.Column)}
            if column_name in column_names:
                return True
    return False


__all__ = ["SqlValidationContext", "ValidatedSql", "validate_sql"]
