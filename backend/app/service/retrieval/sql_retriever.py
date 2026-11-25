"""Read-only structured retrieval from the uploaded-document metadata table."""

from datetime import date, datetime
import logging
from typing import Any

from llama_index.core import SQLDatabase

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
    """Retrieve user-scoped document metadata using the planner's structured filters."""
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

        is_count = query.operation == "count"
        projection = "COUNT(*) AS result_count" if is_count else _DOCUMENT_COLUMNS
        order_and_limit = ""
        if not is_count:
            direction = "ASC" if query.sort_direction == "asc" else "DESC"
            order_and_limit = (
                f" ORDER BY created_at {direction}, document_id {direction} LIMIT :limit"
            )
            parameters["limit"] = min(top_k, _LIST_LIMIT)

        database = SQLDatabase(
            engine, include_tables=[document_table_name], sample_rows_in_table_info=0
        )
        table = engine.dialect.identifier_preparer.quote(document_table_name)
        where_clause = " AND ".join(conditions)
        command = f"SELECT {projection} FROM {table} WHERE {where_clause}{order_and_limit}"
        _, metadata = execute_nl2sql(
            database,
            engine,
            command,
            (document_table_name,),
            parameters,
            max_column_length=None,
        )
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
