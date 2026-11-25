"""Read-only structured retrieval from the uploaded-document metadata table."""

from datetime import date, datetime
import logging
from typing import Any

from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine
from sqlglot import parse

from app.config.embeddings import get_embedding_model
from app.config.llm import get_llama_index_llm
from app.config.settings import document_table_name
from app.observability.tracing import observation
from app.schema.retrieval import RetrievedEvidence, StructuredQuerySpec
from app.service.document_management.repository import get_document_engine
from app.service.retrieval.errors import RetrievalMethodError
from app.service.retrieval.market_sql_retriever import execute_nl2sql

logger = logging.getLogger(__name__)
_LIST_LIMIT = 100
_DOCUMENT_COLUMNS = (
    "document_id, filename, content_type, status, created_at, updated_at, "
    "size_bytes, chunks_created, content_types, image_captions_generated, "
    "embeddings_generated"
)


class _ScopedDocumentSQLDatabase(SQLDatabase):
    """Apply authoritative tenant and planner filters to generated metadata SQL."""

    def __init__(
        self,
        engine: Any,
        projection: str,
        conditions: list[str],
        parameters: dict[str, Any],
        order_and_limit: str,
    ) -> None:
        super().__init__(
            engine,
            include_tables=[document_table_name],
            sample_rows_in_table_info=0,
        )
        table = engine.dialect.identifier_preparer.quote(document_table_name)
        self.query_shape = f"SELECT {projection} FROM {table}"
        self._conditions = " AND ".join(conditions)
        self._parameters = parameters
        self._order_and_limit = order_and_limit

    def run_sql(self, command: str) -> tuple[str, dict[str, Any]]:
        statements = parse(command, read="postgres")
        if statements != parse(self.query_shape, read="postgres"):
            raise ValueError("Generated SQL did not match the scoped metadata query shape.")
        validated_sql = statements[0].sql(dialect="postgres", comments=False)
        scoped_command = (
            f"{validated_sql} WHERE {self._conditions}"
            f"{self._order_and_limit}"
        )
        return execute_nl2sql(
            self,
            self._engine,
            scoped_command,
            (document_table_name,),
            self._parameters,
            max_column_length=None,
        )



def retrieve_structured(
    user_id: str,
    query: StructuredQuerySpec,
    top_k: int,
    document_ids: list[str] | None = None,
) -> list[RetrievedEvidence]:
    """Trace a structured metadata lookup and report its result count."""
    with observation(
        "retrieval.sql.structured",
        as_type="retriever",
        input={"operation": query.operation},
        metadata={
            "top_k": top_k,
            "filters": query.model_dump(mode="json", exclude_none=True),
        },
    ) as span:
        evidence = _retrieve_structured(user_id, query, top_k, document_ids)
        if span is not None:
            span.update(
                output={
                    "result_count": len(evidence),
                    "operation": query.operation,
                    "executed_sql": (
                        evidence[0].metadata.get("executed_sql") if evidence else None
                    ),
                }
            )
        return evidence


def _retrieve_structured(
    user_id: str,
    query: StructuredQuerySpec,
    top_k: int,
    document_ids: list[str] | None = None,
) -> list[RetrievedEvidence]:
    """Retrieve user-scoped document metadata through the NL-to-SQL engine."""
    try:
        engine = get_document_engine()
        conditions = ["user_id = :user_id", "active_status IS TRUE"]
        parameters: dict[str, Any] = {"user_id": user_id}
        if document_ids:
            conditions.append("document_id IN :document_ids")
            parameters["document_ids"] = list(dict.fromkeys(document_ids))

        if query.status is not None:
            conditions.append("status = :status")
            parameters["status"] = query.status
        if query.exclude_status is not None:
            conditions.append("status <> :exclude_status")
            parameters["exclude_status"] = query.exclude_status
        if query.content_type is not None:
            conditions.append("content_type = :content_type")
            parameters["content_type"] = query.content_type
        if query.filename_contains is not None:
            conditions.append(
                "POSITION(LOWER(:filename_contains) IN LOWER(filename)) > 0"
            )
            parameters["filename_contains"] = query.filename_contains
        if query.created_at_from is not None:
            conditions.append("CAST(created_at AS DATE) >= :created_at_from")
            parameters["created_at_from"] = query.created_at_from
        if query.created_at_to is not None:
            conditions.append("CAST(created_at AS DATE) <= :created_at_to")
            parameters["created_at_to"] = query.created_at_to

        # Disabled standalone statements for metadata counts and listings.
        # where_clause = " AND ".join(conditions)
        # if query.operation == "count":
        #     statement = text(
        #         f"""
        #         SELECT COUNT(*) AS result_count
        #         FROM {quoted_table}
        #         WHERE {where_clause}
        #         """
        #     )
        #     if document_ids:
        #         statement = statement.bindparams(
        #             bindparam("document_ids", expanding=True)
        #         )
        #     with engine.connect() as connection:
        #         with connection.begin():
        #             set_local_statement_timeout(connection)
        #             count = int(
        #                 connection.execute(statement, parameters).scalar_one()
        #             )
        #     return [
        #         RetrievedEvidence(
        #             text=f"Matching active documents: {count}.",
        #             source="Uploaded-document metadata",
        #             metadata={
        #                 "operation": "count",
        #                 "result_count": count,
        #                 "status": query.status,
        #                 "exclude_status": query.exclude_status,
        #                 "content_type": query.content_type,
        #             },
        #             source_references=["uploaded-document metadata"],
        #             retrieval_methods=["sql"],
        #         )
        #     ]
        #
        # list_parameters = {
        #     **parameters,
        #     "limit": min(top_k, _LIST_LIMIT),
        # }
        # order_direction = "ASC" if query.sort_direction == "asc" else "DESC"
        # statement = text(
        #     f"""
        #     SELECT document_id, filename, content_type, status, created_at,
        #            updated_at, size_bytes, chunks_created, content_types,
        #            image_captions_generated, embeddings_generated
        #     FROM {quoted_table}
        #     WHERE {where_clause}
        #     ORDER BY created_at {order_direction}, document_id {order_direction}
        #     LIMIT :limit
        #     """
        # )
        # if document_ids:
        #     statement = statement.bindparams(
        #         bindparam("document_ids", expanding=True)
        #     )
        # with engine.connect() as connection:
        #     with connection.begin():
        #         set_local_statement_timeout(connection)
        #         rows = [
        #             dict(row)
        #             for row in connection.execute(
        #                 statement, list_parameters
        #             ).mappings()
        #         ]

        is_count = query.operation == "count"
        projection = "COUNT(*) AS result_count" if is_count else _DOCUMENT_COLUMNS
        order_and_limit = ""
        if not is_count:
            direction = "ASC" if query.sort_direction == "asc" else "DESC"
            order_and_limit = (
                f" ORDER BY created_at {direction}, document_id {direction} LIMIT :limit"
            )
            parameters["limit"] = min(top_k, _LIST_LIMIT)

        database = _ScopedDocumentSQLDatabase(
            engine, projection, conditions, parameters, order_and_limit
        )
        query_engine = NLSQLTableQueryEngine(
            sql_database=database,
            tables=[document_table_name],
            llm=get_llama_index_llm(
                json_output=False, prompt_name="sql.upload_metadata", prefer_ollama=True,
            ),
            embed_model=get_embedding_model(),
            synthesize_response=False,
            handle_sql_errors=False,
        )
        request = "Count matching uploads" if is_count else "List matching uploads"
        response = query_engine.query(
            f"{request}. Use exactly this PostgreSQL SELECT shape: "
            f"{database.query_shape}. The executor applies filters, ordering, and "
            "limits. Do not add clauses, aliases, or comments."
        )
        metadata = response.metadata or {}
        rows = [
            dict(zip(metadata["col_keys"], row, strict=True))
            for row in metadata["result"]
        ]
        executed_sql = metadata["executed_sql"]
        if is_count:
            count = int(rows[0]["result_count"])
            scope_label = " among the selected documents" if document_ids else ""
            type_label = f" ({query.content_type})" if query.content_type else ""
            return [
                RetrievedEvidence(
                    text=f"Matching active documents{scope_label}{type_label}: {count}.",
                    source="Uploaded-document metadata",
                    metadata={
                        "operation": "count",
                        "result_count": count,
                        "status": query.status,
                        "exclude_status": query.exclude_status,
                        "content_type": query.content_type,
                        "executed_sql": executed_sql,
                    },
                    source_references=["uploaded-document metadata"],
                    retrieval_methods=["sql"],
                    document_scope_ids=tuple(parameters.get("document_ids", ())),
                )
            ]

        if not rows:
            return [
                RetrievedEvidence(
                    text="No active documents matched the structured query.",
                    source="Uploaded-document metadata",
                    metadata={
                        "operation": "list",
                        "result_count": 0,
                        "executed_sql": executed_sql,
                    },
                    source_references=["uploaded-document metadata"],
                    retrieval_methods=["sql"],
                )
            ]
        return [_document_evidence(row, executed_sql) for row in rows]
    except Exception as error:
        logger.error(
            "Structured SQL retrieval failed (error_type=%s).",
            type(error).__name__,
        )
        raise RetrievalMethodError("sql") from error


def _document_evidence(row: dict[str, Any], executed_sql: str) -> RetrievedEvidence:
    document_id = str(row["document_id"])
    metadata = {
        key: _format_metadata_value(value)
        for key, value in row.items()
    }
    metadata["executed_sql"] = executed_sql
    content_types = metadata.get("content_types")
    if isinstance(content_types, str):
        metadata["content_types"] = content_types
    details = [
        f"filename: {row['filename']}",
        f"content type: {row['content_type']}",
        f"status: {row['status']}",
        f"created at: {_format_metadata_value(row['created_at'])}",
        f"size bytes: {row['size_bytes']}",
        f"chunks created: {row['chunks_created']}",
    ]
    return RetrievedEvidence(
        text="; ".join(details),
        source=str(row["filename"]),
        metadata=metadata,
        document_id=document_id,
        source_references=[document_id, str(row["filename"])],
        retrieval_methods=["sql"],
    )


def _format_metadata_value(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.strftime("%d-%m-%Y")
    return value
