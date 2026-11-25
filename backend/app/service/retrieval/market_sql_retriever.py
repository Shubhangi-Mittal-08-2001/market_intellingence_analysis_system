"""Read-only NL-to-SQL retrieval over shared market-intelligence tables."""

# from collections import Counter  # Used by the disabled named competitor lookup.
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
    "do not apply a narrower limit unless the user requests one."
)
_DERIVED_METRIC_REQUEST = re.compile(
    r"\b(?:calculate|compute|derive|aggregate|average|mean|sum|total|"
    r"count|percentage|percent|ratio)\b",
    re.I,
)
# Disabled query classifiers for direct market SQL shortcuts.
# _RANK_REQUEST = re.compile(r"\b(?:rank|ranking|ranked|leader|top)\b", re.I)
# _LOW_TO_HIGH_REQUEST = re.compile(
#     r"\b(?:lowest|cheapest|least expensive|ascending|low(?:est)? to high(?:est)?)\b",
#     re.I,
# )
# _HIGH_TO_LOW_REQUEST = re.compile(
#     r"\b(?:highest|greatest|most|descending|high(?:est)? to low(?:est)?)\b",
#     re.I,
# )
# _COMPETITIVE_COVERAGE_REQUEST = re.compile(
#     r"\b(?:compare|comparison|contrast|competitive|competitor|"
#     r"positioning|capabilit(?:y|ies)|product features?|pricing|"
#     r"customer segments?|go[- ]to[- ]market|gtm)\b",
#     re.I,
# )
# _EXPLICIT_MARKET_DATA_SOURCE = re.compile(
#     r"\b(?:persisted|saved|stored|available|existing|internal|market|"
#     r"structured)\s+(?:market\s+)?"
#     r"(?:data|records?|dataset|database|tables?)\b|"
#     r"\b(?:database|dataset|tables?)\b|"
#     r"\b(?:from|using|based on|in)\s+(?:the\s+)?"
#     r"(?:data|records?|tables?|dataset|database)\b",
#     re.I,
# )
# _BRAND_TOKEN_PATTERN = re.compile(
#     r"\b(?:[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*|[A-Z]{2,})\b"
# )
#
#
# def _use_raw_competitive_rows(query: str) -> bool:
#     """Keep the raw-row shortcut for broad requests, not explicit NL-to-SQL asks."""
#     return bool(
#         _COMPETITIVE_COVERAGE_REQUEST.search(query)
#         and not _EXPLICIT_MARKET_DATA_SOURCE.search(query)
#     )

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
            # Disabled direct competitor, raw table, and metric lookups.
            # stage = "named_competitor_sql"
            # named_competitor_evidence = _retrieve_named_competitor_evidence(
            #     query
            # )
            # if named_competitor_evidence is not None:
            #     if span is not None:
            #         span.update(
            #             output={
            #                 "retrieval_strategy": "matched_competitor_rows",
            #                 "result_count": len(named_competitor_evidence),
            #                 "source_references": sorted({
            #                     reference
            #                     for item in named_competitor_evidence
            #                     for reference in item.source_references
            #                 }),
            #             }
            #         )
            #     return named_competitor_evidence
            #
            # # Broad competitor comparisons are raw structured facts. Avoid
            # # spending a model call generating SQL for questions whose
            # # requested dimensions can be answered by the bounded allowlisted
            # # market tables.
            # if _use_raw_competitive_rows(query):
            #     evidence = _retrieve_raw_market_evidence()
            #     if span is not None:
            #         span.update(
            #             output={
            #                 "retrieval_strategy": "raw_allowlisted_market_rows",
            #                 "result_count": len(evidence),
            #                 "source_references": sorted({
            #                     reference
            #                     for item in evidence
            #                     for reference in item.source_references
            #                 }),
            #             }
            #         )
            #     logger.info(
            #         "Market SQL used bounded raw rows for comparative coverage "
            #         "evidence_count=%d.",
            #         len(evidence),
            #     )
            #     return evidence
            #
            # requested_metrics = _requested_market_metrics(query)
            # if requested_metrics:
            #     stage = "structured_metric_sql"
            #     calculate_rank = bool(_RANK_REQUEST.search(query))
            #     evidence, sql_traces = _retrieve_original_market_metrics(
            #         query,
            #         requested_metrics,
            #         calculate_rank=calculate_rank,
            #     )
            #     if _use_raw_competitive_rows(query):
            #         supplemental = _retrieve_raw_market_evidence()
            #         known = {
            #             (item.source, item.text, item.document_id, item.node_id)
            #             for item in evidence
            #         }
            #         for item in supplemental:
            #             identity = (
            #                 item.source,
            #                 item.text,
            #                 item.document_id,
            #                 item.node_id,
            #             )
            #             if identity not in known:
            #                 evidence.append(item)
            #                 known.add(identity)
            #     if span is not None:
            #         span.update(
            #             output={
            #                 "sql_queries": sql_traces,
            #                 "result_count": len(evidence),
            #                 "requested_metrics": requested_metrics,
            #                 "rank_calculated": calculate_rank,
            #                 "source_references": sorted({
            #                     reference
            #                     for item in evidence
            #                     for reference in item.source_references
            #                 }),
            #             }
            #         )
            #     return evidence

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
                    # Disabled fallback to direct raw market SQL.
                    # evidence = _retrieve_raw_market_evidence()
                    # return evidence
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
            # Disabled direct table lookup for supplemental evidence.
            # if _use_raw_competitive_rows(query):
            #     supplemental = _retrieve_raw_market_evidence()
            #     known = {
            #         (item.source, item.text, item.document_id, item.node_id)
            #         for item in evidence
            #     }
            #     for item in supplemental:
            #         identity = (
            #             item.source,
            #             item.text,
            #             item.document_id,
            #             item.node_id,
            #         )
            #         if identity not in known:
            #             evidence.append(item)
            #             known.add(identity)
            #     logger.info(
            #         "Added original market rows for comparative coverage "
            #         "supplemental_count=%d combined_count=%d.",
            #         len(supplemental),
            #         len(evidence),
            #     )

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
            # Disabled direct table fallback on model connection failure.
            # if (
            #     stage == "nl_to_sql_generation_and_execution"
            #     and isinstance(error, APIConnectionError)
            #     and _COMPETITIVE_COVERAGE_REQUEST.search(query)
            #     and _EXPLICIT_MARKET_DATA_SOURCE.search(query)
            # ):
            #     evidence = _retrieve_raw_market_evidence()
            #     logger.warning(
            #         "NL-to-SQL model connection failed; using bounded raw "
            #         "allowlisted market rows for the explicit competitor-data "
            #         "request evidence_count=%d.",
            #         len(evidence),
            #     )
            #     if span is not None:
            #         span.update(
            #             output={
            #                 "fallback": (
            #                     "allowlisted_raw_market_rows_after_nl2sql_"
            #                     "connection_failure"
            #                 ),
            #                 "result_count": len(evidence),
            #             }
            #         )
            #     return evidence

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


# Disabled direct metric SQL and its ranking helpers.
# def _requested_market_metrics(query: str) -> list[str]:
#     """Identify requested market-data dimensions that evidence should cover."""
#     normalized = query.casefold()
#     metrics = []
#     if re.search(r"\bmarket\s+share\b", normalized):
#         metrics.append("market_share")
#     if re.search(
#         r"\b(?:monthly\s+price|monthly\s+pricing|price|prices)\b",
#         normalized,
#     ):
#         metrics.append("monthly_price")
#     if re.search(r"\bdifferentiation\s+score\b", normalized):
#         metrics.append("feature_differentiation")
#     return metrics
#
#
# def _retrieve_original_market_metrics(
#     query: str,
#     metrics: list[str],
#     *,
#     calculate_rank: bool,
# ) -> tuple[list[RetrievedEvidence], list[dict[str, Any]]]:
#     """Read original metric rows by key; rank numeric fields only on request."""
#     row_limit = _MAX_SQL_ROWS
#     engine = get_document_engine()
#     sql_by_metric = {
#         "market_share": (
#             "competitors.estimated_market_share",
#             """
#             SELECT c.competitor_id AS record_id, c.competitor_id,
#                    c.company_name, c.estimated_market_share AS metric_value
#             FROM public.competitors c
#             ORDER BY c.competitor_id
#             LIMIT :limit
#             """,
#             "competitors",
#             "estimated_market_share",
#             "competitor_id",
#         ),
#         "monthly_price": (
#             "pricing_intelligence.monthly_price_usd",
#             """
#             SELECT pi.pricing_id AS record_id, pi.pricing_id,
#                    cp.product_id, c.competitor_id, c.company_name,
#                    cp.product_name, pi.pricing_tier,
#                    pi.monthly_price_usd AS metric_value
#             FROM public.competitor_products cp
#             JOIN public.competitors c ON c.competitor_id = cp.competitor_id
#             LEFT JOIN public.pricing_intelligence pi ON pi.product_id = cp.product_id
#             ORDER BY c.competitor_id, cp.product_id, pi.pricing_id
#             LIMIT :limit
#             """,
#             "pricing_intelligence",
#             "monthly_price_usd",
#             "pricing_id",
#         ),
#         "feature_differentiation": (
#             "product_feature_comparison.differentiation_score",
#             """
#             SELECT pfc.feature_id AS record_id, pfc.feature_id,
#                    cp.product_id, c.competitor_id, c.company_name,
#                    cp.product_name, pfc.feature_name,
#                    pfc.differentiation_score AS metric_value
#             FROM public.competitor_products cp
#             JOIN public.competitors c ON c.competitor_id = cp.competitor_id
#             LEFT JOIN public.product_feature_comparison pfc ON pfc.product_id = cp.product_id
#             ORDER BY c.competitor_id, cp.product_id, pfc.feature_id
#             LIMIT :limit
#             """,
#             "product_feature_comparison",
#             "differentiation_score",
#             "feature_id",
#         ),
#     }
#     evidence: list[RetrievedEvidence] = []
#     traces: list[dict[str, Any]] = []
#     with engine.connect() as connection:
#         with connection.begin():
#             connection.exec_driver_sql("SET TRANSACTION READ ONLY")
#             set_local_statement_timeout(connection, maximum_seconds=10.0)
#             for metric in metrics:
#                 (
#                     source_reference,
#                     statement,
#                     table,
#                     column,
#                     key,
#                 ) = sql_by_metric[metric]
#                 rows = [
#                     dict(row)
#                     for row in connection.execute(
#                         text(statement), {"limit": row_limit + 1}
#                     ).mappings()
#                 ]
#                 rows = _deduplicate_rank_rows(rows, key, source_reference)
#                 truncated = len(rows) > row_limit
#                 rows = rows[:row_limit]
#                 direction = (
#                     _metric_rank_direction(query, metric)
#                     if calculate_rank
#                     else None
#                 )
#                 rank_by_record = (
#                     _rank_numeric_rows(rows, direction)
#                     if direction is not None
#                     else {index: None for index in range(len(rows))}
#                 )
#                 conflict_ids = {
#                     row.get("_conflict_id") for row in rows
#                     if row.get("_conflict_id") is not None
#                 }
#                 ordered_rows = list(enumerate(rows))
#                 if calculate_rank:
#                     ordered_rows.sort(
#                         key=lambda pair: (
#                             rank_by_record.get(pair[0]) is None,
#                             rank_by_record.get(pair[0]) or _MAX_SQL_ROWS + 1,
#                             str(pair[1].get("company_name") or "").casefold(),
#                         )
#                     )
#                 for index, row in ordered_rows:
#                     value = row.get("metric_value")
#                     rank = rank_by_record.get(index)
#                     context = [
#                         f"Competitor: {row.get('company_name')}",
#                     ]
#                     for name in (
#                         "product_name",
#                         "feature_name",
#                         "pricing_tier",
#                     ):
#                         if row.get(name) is not None:
#                             context.append(f"{name}: {row[name]}")
#                     context.append(f"{table}.{column}: {value}")
#                     if calculate_rank:
#                         context.append(
#                             (
#                                 f"Calculated rank ({direction}): unranked due to conflicting source records"
#                                 if row.get("_conflict_id") is not None
#                                 else f"Calculated rank ({direction}): {rank if rank is not None else 'unranked; numeric value unavailable'}"
#                             )
#                         )
#                     flags = []
#                     if row.get("_conflict_id") is not None:
#                         flags.append(
#                             f"Conflicting returned values share {table}.{key}={row['_conflict_id']}."
#                         )
#                     if truncated:
#                         flags.append(
#                             f"Results exceeded the {_MAX_SQL_ROWS}-row evidence limit."
#                         )
#                     primary_keys = {
#                         name: row[name]
#                         for name in ("competitor_id", "product_id", "pricing_id", "feature_id")
#                         if row.get(name) is not None
#                     }
#                     source_references = [
#                         "competitors.company_name",
#                         source_reference,
#                     ]
#                     if row.get("product_name") is not None:
#                         source_references.append("competitor_products.product_name")
#                     if row.get("feature_name") is not None:
#                         source_references.append(
#                             "product_feature_comparison.feature_name"
#                         )
#                     if row.get("pricing_tier") is not None:
#                         source_references.append("pricing_intelligence.pricing_tier")
#                     evidence.append(
#                         RetrievedEvidence(
#                             text="; ".join(context),
#                             source=f"Market intelligence: {table}",
#                             metadata={
#                                 **{
#                                     name: value
#                                     for name, value in row.items()
#                                     if not name.startswith("_")
#                                 },
#                                 "tables": ["competitors", *(
#                                     ["competitor_products"] if row.get("product_id") is not None else []
#                                 ), table],
#                                 "source_column": f"{table}.{column}",
#                                 "record_primary_keys": primary_keys,
#                                 **(
#                                     {
#                                         "rank_direction": direction,
#                                         "rank_calculation": (
#                                             "competition rank computed from the original numeric field; ties share a rank"
#                                         ),
#                                     }
#                                     if calculate_rank else {}
#                                 ),
#                                 "data_quality_flags": flags,
#                             },
#                             source_references=list(dict.fromkeys(source_references)),
#                             retrieval_methods=["sql"],
#                         )
#                     )
#                 traces.append({
#                     "metric": metric,
#                     "sql_query": " ".join(statement.split()),
#                     "source_column": source_reference,
#                     "primary_key": f"{table}.{key}",
#                     "result_count": len(rows),
#                     "conflicting_primary_keys": sorted(str(value) for value in conflict_ids),
#                     "truncated": truncated,
#                 })
#     return evidence, traces
#
#
# def _deduplicate_rank_rows(
#     rows: list[dict[str, Any]],
#     primary_key: str,
#     source_reference: str,
# ) -> list[dict[str, Any]]:
#     """Collapse exact repeated SQL rows, preserving and flagging conflicts."""
#     retained: list[dict[str, Any]] = []
#     first_by_key: dict[Any, dict[str, Any]] = {}
#     for row in rows:
#         key = row.get(primary_key)
#         if key is None:
#             key = tuple(
#                 row.get(name)
#                 for name in ("competitor_id", "product_id", primary_key)
#             )
#         existing = first_by_key.get(key)
#         if existing is None:
#             first_by_key[key] = row
#             retained.append(row)
#             continue
#         existing_values = {k: v for k, v in existing.items() if not k.startswith("_")}
#         current_values = {k: v for k, v in row.items() if not k.startswith("_")}
#         if existing_values == current_values:
#             continue
#         existing["_conflict_id"] = key
#         row["_conflict_id"] = key
#         retained.append(row)
#         logger.warning(
#             "Conflicting SQL evidence for primary key table_column=%s key=%s; preserving both rows.",
#             source_reference,
#             key,
#         )
#     return retained
#
#
# def _rank_numeric_rows(
#     rows: list[dict[str, Any]],
#     direction: str,
# ) -> dict[int, int | None]:
#     """Assign competition ranks from the returned original numeric values."""
#     numeric = [
#         (index, row.get("metric_value"))
#         for index, row in enumerate(rows)
#         if row.get("_conflict_id") is None
#         if isinstance(row.get("metric_value"), (int, float))
#         and not isinstance(row.get("metric_value"), bool)
#     ]
#     numeric.sort(key=lambda item: item[1], reverse=direction == "desc")
#     ranks: dict[int, int | None] = {index: None for index in range(len(rows))}
#     previous_value = object()
#     current_rank = 0
#     for position, (index, value) in enumerate(numeric, start=1):
#         if value != previous_value:
#             current_rank = position
#             previous_value = value
#         ranks[index] = current_rank
#     return ranks
#
#
# def _metric_rank_direction(query: str, metric: str) -> str:
#     """Return the explicitly requested ordering for a market metric."""
#     metric_pattern = {
#         "market_share": r"\bmarket\s+share\b",
#         "monthly_price": r"\b(?:monthly\s+)?price\b",
#         "feature_differentiation": r"\bdifferentiation\s+score\b",
#     }[metric]
#     match = re.search(metric_pattern, query, re.I)
#     context = (
#         query[max(0, match.start() - 36):min(len(query), match.end() + 36)]
#         if match
#         else query
#     )
#     if _LOW_TO_HIGH_REQUEST.search(context) and not _HIGH_TO_LOW_REQUEST.search(context):
#         return "asc"
#     return "desc"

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


# Disabled direct named competitor and raw table lookup implementations.
# def _retrieve_named_competitor_evidence(
#     query: str,
# ) -> list[RetrievedEvidence] | None:
#     """Fetch original rows for company names explicitly present in the query."""
#     engine = get_document_engine()
#     with engine.connect() as connection:
#         with connection.begin():
#             connection.exec_driver_sql("SET TRANSACTION READ ONLY")
#             set_local_statement_timeout(connection, maximum_seconds=10.0)
#             rows = connection.execute(
#                 text(
#                     "SELECT competitor_id, company_name "
#                     "FROM public.competitors WHERE company_name IS NOT NULL "
#                     "AND company_name <> ''"
#                 )
#             ).mappings()
#             companies = [
#                 (row["competitor_id"], str(row["company_name"]))
#                 for row in rows
#             ]
#     query_tokens_in_order = re.findall(r"[a-z0-9]+", query.casefold())
#     query_tokens = set(query_tokens_in_order)
#     named_query_tokens = set(query_tokens)
#     companies_with_tokens = [
#         (
#             competitor_id,
#             name,
#             re.findall(r"[a-z0-9]+", name.casefold()),
#         )
#         for competitor_id, name in companies
#     ]
#     first_name_tokens = [
#         name_tokens[0]
#         for _, _, name_tokens in companies_with_tokens
#         if name_tokens
#     ]
#     token_counts = Counter(first_name_tokens)
#     normalized_query = f" {' '.join(query_tokens_in_order)} "
#     competitor_ids = []
#     for competitor_id, _, name_tokens in companies_with_tokens:
#         if not name_tokens:
#             continue
#         normalized_name = f" {' '.join(name_tokens)} "
#         matches_full_name = normalized_name in normalized_query
#         brand_token = name_tokens[0]
#         matches_unique_brand = (
#             len(brand_token) >= 6
#             and brand_token in query_tokens
#             and brand_token in named_query_tokens
#             and token_counts.get(brand_token) == 1
#         )
#         if matches_full_name or matches_unique_brand:
#             competitor_ids.append(competitor_id)
#     if not competitor_ids:
#         return None
#
#     evidence = _retrieve_raw_market_evidence(competitor_ids=competitor_ids)
#     logger.info(
#         "Market SQL matched named competitors count=%d evidence_count=%d.",
#         len(competitor_ids),
#         len(evidence),
#     )
#     return evidence
#
#
# def _retrieve_raw_market_evidence(
#     *,
#     competitor_ids: list[int] | None = None,
# ) -> list[RetrievedEvidence]:
#     """Fetch bounded original market rows, optionally for matched competitors."""
#     competitor_filter = (
#         "WHERE competitor_id = ANY(:competitor_ids)"
#         if competitor_ids is not None
#         else ""
#     )
#     product_filter = (
#         "WHERE cp.competitor_id = ANY(:competitor_ids)"
#         if competitor_ids is not None
#         else ""
#     )
#     queries = [
#         (
#             "competitors",
#             f"""SELECT competitor_id, company_name, headquarters_region,
#                        founded_year, market_segment, estimated_market_share,
#                        funding_stage
#                 FROM public.competitors
#                 {competitor_filter}
#                 ORDER BY competitor_id LIMIT :limit""",
#             [
#                 "competitors.competitor_id",
#                 "competitors.company_name",
#                 "competitors.market_segment",
#                 "competitors.headquarters_region",
#                 "competitors.founded_year",
#                 "competitors.estimated_market_share",
#                 "competitors.funding_stage",
#             ],
#         ),
#         (
#             "competitor_products",
#             f"""SELECT c.company_name, c.market_segment, cp.product_id,
#                        cp.product_name, cp.product_category, cp.pricing_model,
#                        cp.launch_year, cp.product_status
#                 FROM public.competitor_products cp
#                 JOIN public.competitors c ON c.competitor_id = cp.competitor_id
#                 {product_filter}
#                 ORDER BY cp.product_id LIMIT :limit""",
#             [
#                 "competitors.company_name",
#                 "competitors.market_segment",
#                 "competitor_products.product_id",
#                 "competitor_products.product_name",
#                 "competitor_products.product_category",
#                 "competitor_products.pricing_model",
#                 "competitor_products.launch_year",
#                 "competitor_products.product_status",
#             ],
#         ),
#         (
#             "pricing_intelligence",
#             f"""SELECT pi.pricing_id, c.company_name, c.market_segment, cp.product_name,
#                        pi.pricing_tier, pi.monthly_price_usd,
#                        pi.target_customer_segment, pi.pricing_strategy
#                 FROM public.pricing_intelligence pi
#                 JOIN public.competitor_products cp ON cp.product_id = pi.product_id
#                 JOIN public.competitors c ON c.competitor_id = cp.competitor_id
#                 {product_filter}
#                 ORDER BY pi.pricing_id LIMIT :limit""",
#             [
#                 "pricing_intelligence.pricing_id",
#                 "competitors.company_name",
#                 "competitors.market_segment",
#                 "competitor_products.product_name",
#                 "pricing_intelligence.pricing_tier",
#                 "pricing_intelligence.monthly_price_usd",
#                 "pricing_intelligence.target_customer_segment",
#                 "pricing_intelligence.pricing_strategy",
#             ],
#         ),
#         (
#             "product_feature_comparison",
#             f"""SELECT pfc.feature_id, c.company_name, c.market_segment, cp.product_name,
#                        pfc.feature_name, pfc.feature_category,
#                        pfc.feature_availability, pfc.differentiation_score
#                 FROM public.product_feature_comparison pfc
#                 JOIN public.competitor_products cp ON cp.product_id = pfc.product_id
#                 JOIN public.competitors c ON c.competitor_id = cp.competitor_id
#                 {product_filter}
#                 ORDER BY pfc.feature_id LIMIT :limit""",
#             [
#                 "competitors.company_name",
#                 "competitors.market_segment",
#                 "competitor_products.product_name",
#                 "product_feature_comparison.feature_id",
#                 "product_feature_comparison.feature_name",
#                 "product_feature_comparison.feature_category",
#                 "product_feature_comparison.feature_availability",
#                 "product_feature_comparison.differentiation_score",
#             ],
#         ),
#     ]
#     rows_by_table: list[tuple[str, list[str], list[dict[str, Any]]]] = []
#     engine = get_document_engine()
#     with engine.connect() as connection:
#         with connection.begin():
#             connection.exec_driver_sql("SET TRANSACTION READ ONLY")
#             set_local_statement_timeout(connection, maximum_seconds=10.0)
#             for table, statement, source_columns in queries:
#                 parameters: dict[str, Any] = {"limit": _MAX_SQL_ROWS + 1}
#                 if competitor_ids is not None:
#                     parameters["competitor_ids"] = competitor_ids
#                 rows = [
#                     dict(row)
#                     for row in connection.execute(
#                         text(statement), parameters
#                     ).mappings()
#                 ]
#                 if len(rows) > _MAX_SQL_ROWS:
#                     rows = rows[:_MAX_SQL_ROWS]
#                 rows_by_table.append((table, source_columns, rows))
#
#     evidence = []
#     for table, source_columns, rows in rows_by_table:
#         for values in rows:
#             details = "; ".join(
#                 f"{column}: {value}"
#                 for column, value in values.items()
#                 if value is not None
#             )
#             evidence.append(
#                 RetrievedEvidence(
#                     text=details,
#                     source=f"Market intelligence: {table}",
#                     metadata={
#                         "tables": [table],
#                         "source_columns": source_columns,
#                         "record_primary_keys": {
#                             key: value
#                             for key, value in values.items()
#                             if key.endswith("_id") and value is not None
#                         },
#                         "raw_data_fallback": True,
#                     },
#                     source_references=source_columns,
#                     retrieval_methods=["sql"],
#                 )
#             )
#     return evidence
