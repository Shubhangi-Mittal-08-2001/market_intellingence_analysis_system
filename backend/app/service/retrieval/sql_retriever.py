"""Read-only structured retrieval from the uploaded-document metadata table."""

from datetime import date, datetime
import logging
from typing import Any

from sqlalchemy import bindparam, text

from app.config.settings import document_table_name
from app.observability.tracing import observation
from app.schema.retrieval import RetrievedEvidence, StructuredQuerySpec
from app.service.document_management.repository import get_document_engine
from app.service.query_budget import set_local_statement_timeout
from app.service.retrieval.errors import RetrievalMethodError

logger = logging.getLogger(__name__)
_LIST_LIMIT = 100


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
                }
            )
        return evidence


def _retrieve_structured(
    user_id: str,
    query: StructuredQuerySpec,
    top_k: int,
    document_ids: list[str] | None = None,
) -> list[RetrievedEvidence]:
    """Run fixed, parameterized SELECT statements for the user's metadata."""
    try:
        engine = get_document_engine()
        quoted_table = engine.dialect.identifier_preparer.quote(document_table_name)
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

        where_clause = " AND ".join(conditions)
        if query.operation == "count":
            statement = text(
                f"""
                SELECT COUNT(*) AS result_count
                FROM {quoted_table}
                WHERE {where_clause}
                """
            )
            if document_ids:
                statement = statement.bindparams(
                    bindparam("document_ids", expanding=True)
                )
            with engine.connect() as connection:
                with connection.begin():
                    set_local_statement_timeout(connection)
                    count = int(
                        connection.execute(statement, parameters).scalar_one()
                    )
            return [
                RetrievedEvidence(
                    text=f"Matching active documents: {count}.",
                    source="Uploaded-document metadata",
                    metadata={
                        "operation": "count",
                        "result_count": count,
                        "status": query.status,
                        "exclude_status": query.exclude_status,
                        "content_type": query.content_type,
                    },
                    source_references=["uploaded-document metadata"],
                    retrieval_methods=["sql"],
                )
            ]

        list_parameters = {
            **parameters,
            "limit": min(top_k, _LIST_LIMIT),
        }
        order_direction = "ASC" if query.sort_direction == "asc" else "DESC"
        statement = text(
            f"""
            SELECT document_id, filename, content_type, status, created_at,
                   updated_at, size_bytes, chunks_created, content_types,
                   image_captions_generated, embeddings_generated
            FROM {quoted_table}
            WHERE {where_clause}
            ORDER BY created_at {order_direction}, document_id {order_direction}
            LIMIT :limit
            """
        )
        if document_ids:
            statement = statement.bindparams(
                bindparam("document_ids", expanding=True)
            )
        with engine.connect() as connection:
            with connection.begin():
                set_local_statement_timeout(connection)
                rows = [
                    dict(row)
                    for row in connection.execute(
                        statement, list_parameters
                    ).mappings()
                ]

        if not rows:
            return [
                RetrievedEvidence(
                    text="No active documents matched the structured query.",
                    source="Uploaded-document metadata",
                    metadata={"operation": "list", "result_count": 0},
                    source_references=["uploaded-document metadata"],
                    retrieval_methods=["sql"],
                )
            ]
        return [_document_evidence(row) for row in rows]
    except Exception as error:
        logger.error(
            "Structured SQL retrieval failed (error_type=%s).",
            type(error).__name__,
        )
        raise RetrievalMethodError("sql") from error


def _document_evidence(row: dict[str, Any]) -> RetrievedEvidence:
    document_id = str(row["document_id"])
    metadata = {
        key: _format_metadata_value(value)
        for key, value in row.items()
    }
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
