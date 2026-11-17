"""Read-only NL-to-SQL retrieval over shared market-intelligence tables."""

from functools import lru_cache
import logging
from typing import Any

from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine
from sqlalchemy import text
from sqlglot import exp, parse

from app.config.embeddings import get_embedding_model
from app.config.llm import get_llama_index_llm
from app.observability.tracing import observation
from app.schema.retrieval import RetrievedEvidence
from app.service.document_management.repository import get_document_engine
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
    "the four listed tables and generate one read-only SELECT query."
)


class _ReadOnlyMarketSQLDatabase(SQLDatabase):
    """Validate generated SQL and execute it in a read-only transaction."""

    def run_sql(self, command: str) -> tuple[str, dict[str, Any]]:
        safe_command, table_names = _validate_market_query(command)
        with self._engine.connect() as connection:
            with connection.begin():
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                connection.exec_driver_sql(
                    "SET LOCAL statement_timeout = '10000ms'"
                )
                result = connection.execute(text(safe_command))
                if not result.returns_rows:
                    return "", {}
                rows = [
                    tuple(
                        self.truncate_word(
                            value,
                            length=_MAX_COLUMN_LENGTH,
                        )
                        if isinstance(value, str)
                        else value
                        for value in row
                    )
                    for row in result.fetchall()
                ]
                columns = list(result.keys())
        return str(rows), {
            "result": rows,
            "col_keys": columns,
            "tables": table_names,
        }


@lru_cache(maxsize=1)
def _create_market_query_engine() -> NLSQLTableQueryEngine:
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
        llm=get_llama_index_llm(json_output=False),
        embed_model=get_embedding_model(),
        context_str_prefix=_TABLE_CONTEXT,
        synthesize_response=False,
        handle_sql_errors=False,
    )


def retrieve_market_data(
    query: str,
    top_k: int,
) -> list[RetrievedEvidence]:
    """Translate a market-data question to allowlisted, bounded SQL evidence."""
    with observation(
        "retrieval.market_nl2sql",
        as_type="retriever",
        input={"query": query},
        metadata={"top_k": top_k, "allowed_tables": MARKET_DATA_TABLES},
    ) as span:
        try:
            response = _create_market_query_engine().query(query)
            response_metadata = response.metadata or {}
            rows = response_metadata.get("result")
            columns = response_metadata.get("col_keys")
            sql_query = response_metadata.get("sql_query")
            if not isinstance(rows, list) or not isinstance(columns, list):
                raise ValueError("NL-to-SQL returned incomplete result metadata.")

            _, table_names = _validate_market_query(sql_query)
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
                    )
                ]

            evidence = []
            for row in rows[:top_k]:
                if len(row) != len(columns):
                    raise ValueError(
                        "NL-to-SQL returned a row with an invalid shape."
                    )
                values = dict(zip(columns, row, strict=True))
                table_label = ", ".join(table_names)
                details = "; ".join(
                    f"{column}: {value}"
                    for column, value in values.items()
                )
                evidence.append(
                    RetrievedEvidence(
                        text=details,
                        source=f"Market intelligence: {table_label}",
                        metadata={
                            **values,
                            "tables": table_names,
                            "sql_query": sql_query,
                        },
                        source_references=list(table_names),
                        retrieval_methods=["sql"],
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
            logger.error(
                "Market NL-to-SQL retrieval failed (error_type=%s).",
                type(error).__name__,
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
