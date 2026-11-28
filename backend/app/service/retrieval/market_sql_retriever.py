"""Read-only NL-to-SQL retrieval over shared market-intelligence tables."""

from functools import lru_cache
import logging
import re
from time import perf_counter
from typing import Any

from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine
from sqlalchemy import bindparam, text
from sqlalchemy import inspect
from sqlglot import exp, parse

from app.config.embeddings import get_embedding_model
from app.config.llm import get_llama_index_llm
from app.observability.tracing import observation, update_current_observation
from app.schema.retrieval import RetrievedEvidence
from app.service.document_management.repository import get_document_engine
from app.service.query_budget import set_local_statement_timeout
from app.service.retrieval.errors import RetrievalMethodError

logger = logging.getLogger(__name__)

MARKET_DATA_TABLES = (
    "competitors",
    "competitor_products",
    "product_feature_comparison",
    "pricing_intelligence",
)
_MAX_SQL_ROWS = 100
_MAX_COLUMN_LENGTH = 1000
_BLOCKED_FUNCTIONS = {
    "lo_export",
    "lo_import",
    "nextval",
    "pg_advisory_lock",
    "pg_read_binary_file",
    "pg_read_file",
    "pg_sleep",
    "pg_stat_file",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "pg_logical_emit_message",
    "pg_notify",
    "set_config",
    "setval",
}
_TABLE_CONTEXT = (
    "This is shared market-intelligence data. Join competitor_products to "
    "competitors using competitor_id. Join product_feature_comparison and "
    "pricing_intelligence to competitor_products using product_id. Use only "
    "the four listed tables and generate one read-only SELECT query. Use "
    "only column names present in the supplied schema. Select original "
    "columns and preserve their names and values. Do not invent columns, "
    "calculate aggregates, ranks, averages, or scores unless the user "
    "explicitly requests a derived calculation. A feature-level score is "
    "not an overall product score. Do not rank categorical labels. A request "
    "for a recommendation, comparison, opportunity, risk, trade-off, or target "
    "segment is for evidence retrieval and analytical synthesis; do not turn it "
    "into a SQL score, weighted formula, or inferred market metric. Select "
    "available source columns and let the answer synthesis explain the trade-offs. "
    "For a product inventory, select product_name from competitor_products and "
    "do not apply a narrower limit unless the user requests one. In requests "
    "that also ask for a report, query only the requested market-table fields. "
    "Match named products and tiers case-insensitively. For active-product "
    "launch dates, filter on product_status, select product_name and launch_year, "
    "and honor the requested year order. For a monthly tier price, use "
    "pricing_intelligence.monthly_price_usd and pricing_tier."
)
_DERIVED_METRIC_REQUEST = re.compile(
    r"\b(?:calculate|compute|derive|aggregate|average|mean|sum|total|"
    r"count|percentage|percent|ratio)\b",
    re.I,
)

class _ReadOnlyMarketSQLDatabase(SQLDatabase):
    """Validate generated SQL and execute it in a read-only transaction."""

    def run_sql(self, command: str) -> tuple[str, dict[str, Any]]:
        """Validate and execute one market query in a read-only transaction."""
        safe_command, table_names = _validate_market_query(command)
        return execute_nl2sql(self, self._engine, safe_command, table_names)


def execute_nl2sql(
    database: SQLDatabase,
    engine: Any,
    command: str,
    tables: tuple[str, ...],
    parameters: dict[str, Any] | None = None,
    *,
    max_column_length: int | None = _MAX_COLUMN_LENGTH,
) -> tuple[str, dict[str, Any]]:
    """Execute validated NL-to-SQL and record the statement sent to the driver."""
    statement = text(command)
    if parameters and "document_ids" in parameters:
        statement = statement.bindparams(bindparam("document_ids", expanding=True))
    with observation(
        "retrieval.nl2sql.execute",
        input={"executed_sql": command, "tables": tables},
    ) as span:
        with engine.connect() as connection:
            with connection.begin():
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                set_local_statement_timeout(connection, maximum_seconds=10.0)
                logger.info("Executing NL-to-SQL statement sql=%r.", command)
                result = connection.execute(statement, parameters or {})
                columns = list(result.keys())
                rows = [
                    tuple(
                        database.truncate_word(value, length=max_column_length)
                        if max_column_length is not None and isinstance(value, str)
                        else value
                        for value in row
                    )
                    for row in result.fetchall()
                ]
        if span is not None:
            update_current_observation(
                output={"row_count": len(rows), "columns": columns}
            )
    return str(rows), {
        "result": rows,
        "col_keys": columns,
        "tables": tables,
        "executed_sql": command,
    }


@lru_cache(maxsize=1)
def _create_market_query_engine() -> NLSQLTableQueryEngine:
    """Create a schema-limited NL-to-SQL engine for market-intelligence data."""
    engine = get_document_engine()
    if engine.dialect.name != "postgresql":
        raise RuntimeError("Market NL-to-SQL requires a PostgreSQL database.")

    sql_database = _ReadOnlyMarketSQLDatabase(
        engine,
        include_tables=list(MARKET_DATA_TABLES),
        sample_rows_in_table_info=0,
    )
    return NLSQLTableQueryEngine(
        sql_database=sql_database,
        tables=list(MARKET_DATA_TABLES),
        llm=get_llama_index_llm(json_output=False, prompt_name="sql.market_data"),
        embed_model=get_embedding_model(),
        context_str_prefix=_TABLE_CONTEXT,
        synthesize_response=False,
        handle_sql_errors=False,
    )


def initialize_market_query_engine() -> None:
    """Load the allowlisted SQL schema before the first user query."""
    started_at = perf_counter()
    _create_market_query_engine()
    logger.info(
        "Market NL-to-SQL engine initialized elapsed_ms=%.1f.",
        (perf_counter() - started_at) * 1000,
    )


def retrieve_market_data(
    query: str,
    top_k: int,
) -> list[RetrievedEvidence]:
    """Translate a market-data question to allowlisted, bounded SQL evidence."""
    started_at = perf_counter()
    stage = "nl_to_sql_engine_initialization"
    with observation(
        "retrieval.market_nl2sql",
        as_type="retriever",
        input={"query": query},
        metadata={"top_k": top_k, "allowed_tables": MARKET_DATA_TABLES},
    ) as span:
        try:
            engine_started_at = perf_counter()
            query_engine = _create_market_query_engine()
            logger.debug(
                "Market NL-to-SQL engine lookup completed elapsed_ms=%.1f.",
                (perf_counter() - engine_started_at) * 1000,
            )
            stage = "nl_to_sql_generation_and_execution"
            response = query_engine.query(query)
            response_metadata = response.metadata or {}
            rows = response_metadata.get("result")
            columns = response_metadata.get("col_keys")
            generated_sql = response_metadata.get("sql_query")
            sql_query = response_metadata.get("executed_sql")
            table_names = response_metadata.get("tables")
            if (
                not isinstance(rows, list)
                or not isinstance(columns, list)
                or not isinstance(generated_sql, str)
                or not isinstance(sql_query, str)
                or not table_names
            ):
                raise ValueError("NL-to-SQL returned incomplete execution metadata.")

            stage = "shape_sql_results"
            if not _DERIVED_METRIC_REQUEST.search(query):
                columns, rows, removed_outputs = (
                    _remove_unrequested_metric_projections(
                        generated_sql,
                        columns,
                        rows,
                    )
                )
                if removed_outputs:
                    logger.warning(
                        "Discarded unrequested computed SQL outputs "
                        "outputs=%s; retaining raw result columns=%d.",
                        ",".join(removed_outputs),
                        len(columns),
                    )
                    if span is not None:
                        span.update(
                            output={
                                "generated_sql": generated_sql,
                                "discarded_computed_outputs": removed_outputs,
                                "retained_columns": columns,
                                "stage": "unrequested_computations_removed",
                            }
                        )
                if not columns or (removed_outputs and not rows):
                    update_current_observation(
                        output={"sql_query": sql_query, "result_count": 0}
                    )
                    return []
            if not rows:
                if span is not None:
                    span.update(
                        output={
                            "sql_query": sql_query,
                            "tables": table_names,
                            "columns": columns,
                            "result_count": 0,
                        }
                    )
                return [
                    RetrievedEvidence(
                        text="No matching market-intelligence records were found.",
                        source="Market intelligence dataset",
                        metadata={
                            "tables": table_names,
                            "sql_query": sql_query,
                            "result_count": 0,
                        },
                        source_references=list(table_names),
                        retrieval_methods=["sql"],
                        is_shared_market_data=True,
                    )
                ]

            if any(len(row) != len(columns) for row in rows):
                raise ValueError("NL-to-SQL returned a row with an invalid shape.")
            result_rows = [
                dict(zip(columns, row, strict=True))
                for row in rows[:_MAX_SQL_ROWS]
            ]
            deduplicated_rows = _deduplicate_market_result_rows(result_rows)
            evidence = []
            for values, data_quality_flags in deduplicated_rows[:_MAX_SQL_ROWS]:
                primary_keys = {
                    key.removeprefix("__pk_"): value
                    for key, value in values.items()
                    if key.startswith("__pk_") and value is not None
                }
                public_values = {
                    key: value
                    for key, value in values.items()
                    if not key.startswith("__pk_")
                }
                column_references = _column_source_references(
                    generated_sql,
                    public_values.keys(),
                    table_names,
                )
                table_label = ", ".join(table_names)
                details = "; ".join(
                    f"{column}: {value}"
                    for column, value in public_values.items()
                )
                evidence.append(
                    RetrievedEvidence(
                        text=details,
                        source=f"Market intelligence: {table_label}",
                        metadata={
                            **public_values,
                            "tables": table_names,
                            "sql_query": sql_query,
                            "record_primary_keys": primary_keys,
                            "data_quality_flags": data_quality_flags,
                            "source_columns": column_references,
                        },
                        source_references=column_references or list(table_names),
                        retrieval_methods=["sql"],
                        is_shared_market_data=True,
                    )
                )

            if span is not None:
                span.update(
                    output={
                        "sql_query": sql_query,
                        "tables": table_names,
                        "columns": columns,
                        "result_count": len(evidence),
                    }
                )
            return evidence
        except Exception as error:
            cause = error
            while cause.__cause__ is not None:
                cause = cause.__cause__
            
            driver_error = getattr(cause, "orig", cause)
            diagnostic = getattr(driver_error, "diag", None)
            sqlstate = (
                getattr(driver_error, "sqlstate", None)
                or getattr(driver_error, "pgcode", None)
                or "unavailable"
            )
            cause_message = getattr(diagnostic, "message_primary", None)
            if not cause_message and driver_error is cause:
                cause_message = str(cause).splitlines()[0]
            if not cause_message:
                cause_message = "unavailable"
            cause_message = re.sub(
                r"(?i)(postgres(?:ql)?(?:\+\w+)?://)[^@\s]+@",
                r"\1<redacted>@",
                cause_message,
            )
            cause_message = re.sub(
                r"(?i)(password|pwd)=\S+",
                r"\1=<redacted>",
                cause_message,
            )
            logger.error(
                "Market NL-to-SQL retrieval failed stage=%s error_type=%s "
                "cause_type=%s sqlstate=%s cause_message=%s elapsed_ms=%.1f.",
                stage,
                type(error).__name__,
                type(cause).__name__,
                sqlstate,
                cause_message[:240],
                (perf_counter() - started_at) * 1000,
            )
            raise RetrievalMethodError("sql") from error

def _validate_market_query(command: str) -> tuple[str, tuple[str, ...]]:
    """Permit one SELECT over only the configured market tables."""
    statements = [
        statement
        for statement in parse(command, read="postgres")
        if statement
    ]
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("Generated SQL must contain exactly one SELECT query.")

    query = statements[0]
    for select in query.find_all(exp.Select):
        if select.args.get("into") or select.args.get("locks"):
            raise ValueError("Generated SQL cannot write or lock rows.")
    for function in query.find_all(exp.Func):
        function_name = (function.name or function.sql_name()).casefold()
        if (
            function_name in _BLOCKED_FUNCTIONS
            or function_name.startswith("dblink")
        ):
            raise ValueError("Generated SQL contains a disallowed function.")

    cte_names = {
        cte.alias_or_name.casefold()
        for cte in query.find_all(exp.CTE)
    }
    referenced_tables = set()
    for table in query.find_all(exp.Table):
        table_name = table.name.casefold()
        if table_name in cte_names:
            continue
        if (
            table.catalog
            or table.db.casefold() not in {"", "public"}
            or table_name not in MARKET_DATA_TABLES
        ):
            raise ValueError("Generated SQL referenced a disallowed table.")
        referenced_tables.add(table_name)
    if not referenced_tables:
        raise ValueError("Generated SQL must query a market-intelligence table.")

    schema_columns = _market_schema_columns()
    columns_by_table = _market_columns_by_table()
    aliases = {
        table.alias_or_name.casefold(): table.name.casefold()
        for table in query.find_all(exp.Table)
        if table.name.casefold() in referenced_tables
    }
    projection_aliases = {
        projection.alias.casefold()
        for projection in query.find_all(exp.Expression)
        if isinstance(projection, exp.Alias) and projection.alias
    }
    unknown_columns = set()
    for column in query.find_all(exp.Column):
        if not column.name:
            continue
        column_name = column.name.casefold()
        if column_name in cte_names or column_name in projection_aliases:
            continue
        source_table = aliases.get(column.table.casefold()) if column.table else None
        valid = (
            column_name in columns_by_table.get(source_table, frozenset())
            if source_table is not None
            else column_name in schema_columns
        )
        if not valid:
            unknown_columns.add(
                f"{source_table}.{column_name}"
                if source_table is not None
                else column_name
            )
    if unknown_columns:
        raise ValueError(
            "Generated SQL referenced columns absent from the live schema: "
            + ", ".join(sorted(unknown_columns))
        )

    _add_primary_key_projections(query, referenced_tables, cte_names)

    limit = query.args.get("limit")
    limit_value = limit.expression if limit is not None else None
    if (
        limit_value is None
        or not isinstance(limit_value, exp.Literal)
        or not limit_value.is_int
        or int(limit_value.this) > _MAX_SQL_ROWS
    ):
        query.set(
            "limit",
            exp.Limit(expression=exp.Literal.number(_MAX_SQL_ROWS)),
        )

    table_names = tuple(sorted(referenced_tables))
    return query.sql(dialect="postgres"), table_names


@lru_cache(maxsize=1)
def _market_schema_columns() -> frozenset[str]:
    """Return actual allowlisted column names for generated-SQL validation."""
    inspector = inspect(get_document_engine())
    return frozenset(
        column["name"].casefold()
        for table in MARKET_DATA_TABLES
        for column in inspector.get_columns(table)
    )


@lru_cache(maxsize=1)
def _market_schema_primary_keys() -> dict[str, tuple[str, ...]]:
    """Return primary-key metadata for the allowlisted market tables."""
    inspector = inspect(get_document_engine())
    return {
        table: tuple(
            inspector.get_pk_constraint(table).get("constrained_columns") or ()
        )
        for table in MARKET_DATA_TABLES
    }


@lru_cache(maxsize=1)
def _market_columns_by_table() -> dict[str, frozenset[str]]:
    """Return available columns for each allowlisted market table."""
    inspector = inspect(get_document_engine())
    return {
        table: frozenset(
            column["name"].casefold()
            for column in inspector.get_columns(table)
        )
        for table in MARKET_DATA_TABLES
    }


def _column_source_references(
    command: str,
    output_columns: Any,
    table_names: tuple[str, ...],
) -> list[str]:
    """Map projected output labels back to their base table columns."""
    statements = [statement for statement in parse(command, read="postgres") if statement]
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        return list(table_names)
    query = statements[0]
    aliases = {
        table.alias_or_name.casefold(): table.name.casefold()
        for table in query.find_all(exp.Table)
        if table.name.casefold() in table_names
    }
    output_names = {str(column).casefold() for column in output_columns}
    references: list[str] = []
    for select in query.find_all(exp.Select):
        for projection in select.expressions:
            label = (
                projection.alias.casefold()
                if isinstance(projection, exp.Alias) and projection.alias
                else projection.name.casefold()
                if isinstance(projection, exp.Column)
                else ""
            )
            if label and label not in output_names:
                continue
            expression = projection.this if isinstance(projection, exp.Alias) else projection
            for column in expression.find_all(exp.Column):
                source_table = aliases.get(column.table.casefold()) if column.table else None
                if source_table is None:
                    candidates = [
                        table
                        for table in table_names
                        if column.name.casefold()
                        in _market_columns_by_table().get(table, frozenset())
                    ]
                    if len(candidates) == 1:
                        source_table = candidates[0]
                if source_table is not None:
                    reference = f"{source_table}.{column.name}"
                    if reference not in references:
                        references.append(reference)
    return references


def _add_primary_key_projections(
    query: exp.Query,
    referenced_tables: set[str],
    cte_names: set[str],
) -> None:
    """Project base-row keys for safe result deduplication when row-level."""
    if (
        cte_names
        or query.find(exp.Subquery)
        or query.find(exp.Group)
        or query.args.get("distinct")
        or any(query.find_all(exp.AggFunc))
    ):
        return
    if not isinstance(query, exp.Select):
        return
    existing_aliases = {
        projection.alias.casefold()
        for projection in query.expressions
        if isinstance(projection, exp.Alias) and projection.alias
    }
    for table in query.find_all(exp.Table):
        table_name = table.name.casefold()
        if table_name not in referenced_tables:
            continue
        alias = table.alias_or_name
        for primary_key in _market_schema_primary_keys().get(table_name, ()):
            result_alias = f"__pk_{table_name}_{primary_key}".casefold()
            if result_alias in existing_aliases:
                continue
            query.append(
                "expressions",
                exp.column(primary_key, table=alias).as_(result_alias),
            )
            existing_aliases.add(result_alias)


def _deduplicate_market_result_rows(
    rows: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], list[str]]]:
    """Deduplicate identical PK rows; preserve conflicting values with flags."""
    if not rows:
        return []
    key_columns = sorted(
        key for key in rows[0] if key.startswith("__pk_")
    )
    if not key_columns:
        return [(row, []) for row in rows]
    retained: list[tuple[dict[str, Any], list[str]]] = []
    first_by_key: dict[tuple[Any, ...], tuple[dict[str, Any], int]] = {}
    for row in rows:
        key = tuple(row.get(column) for column in key_columns)
        existing = first_by_key.get(key)
        if existing is None:
            first_by_key[key] = (row, len(retained))
            retained.append((row, []))
            continue
        first_row, first_index = existing
        visible = lambda value: {
            name: item
            for name, item in value.items()
            if not name.startswith("__pk_")
        }
        if visible(first_row) == visible(row):
            continue
        flag = "Conflicting projected values share primary-key tuple " + repr(key)
        retained[first_index][1].append(flag)
        retained.append((row, [flag]))
        logger.warning(
            "Conflicting market SQL rows share primary_key_tuple=%s; preserving both.",
            key,
        )
    return retained


def _remove_unrequested_metric_projections(
    command: str,
    columns: list[str],
    rows: list[list[Any]],
) -> tuple[list[str], list[list[Any]], list[str]]:
    """Drop computed SELECT outputs when the request did not ask for them."""
    statements = [statement for statement in parse(command, read="postgres") if statement]
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("Generated SQL must contain one query.")
    selects = list(statements[0].find_all(exp.Select))
    computed_selects = [
        select
        for select in selects
        if any(
            not isinstance(
                projection.this if isinstance(projection, exp.Alias) else projection,
                (exp.Column, exp.Star),
            )
            for projection in select.expressions
        )
    ]
    if not computed_selects:
        return columns, rows, []
    if len(selects) != 1 or not isinstance(statements[0], exp.Select):
        return [], [], ["computed projection in nested SQL"]

    projections = statements[0].expressions
    computed_indexes = set()
    computed_labels = set()
    for index, projection in enumerate(projections):
        expression = projection.this if isinstance(projection, exp.Alias) else projection
        if isinstance(expression, (exp.Column, exp.Star)):
            continue
        computed_indexes.add(index)
        label = (
            projection.alias
            if isinstance(projection, exp.Alias) and projection.alias
            else expression.output_name
        )
        if label:
            computed_labels.add(label.casefold())

    if not computed_indexes:
        return columns, rows, []

    if len(projections) == len(columns):
        removed_indexes = computed_indexes
    else:
        removed_indexes = {
            index
            for index, column in enumerate(columns)
            if column.casefold() in computed_labels
        }
    if not removed_indexes:
        labels = [
            projection.alias
            if isinstance(projection, exp.Alias) and projection.alias
            else (
                projection.this if isinstance(projection, exp.Alias) else projection
            ).output_name
            for index, projection in enumerate(projections)
            if index in computed_indexes
        ]
        return [], [], [label or "unmapped computed output" for label in labels]

    removed_outputs = [
        columns[index]
        for index in sorted(removed_indexes)
        if index < len(columns)
    ]
    retained_indexes = [
        index for index in range(len(columns)) if index not in removed_indexes
    ]
    return (
        [columns[index] for index in retained_indexes],
        [
            [row[index] for index in retained_indexes]
            for row in rows
        ],
        removed_outputs,
    )