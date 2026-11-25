"""Persistence for uploaded documents and their ingestion status."""

from datetime import date
from functools import lru_cache
import json
import logging
from typing import Any

from sqlalchemy import bindparam, create_engine, inspect, text
from sqlalchemy.engine import Engine, make_url

from app.config.settings import database_timezone, database_url, document_table_name
from app.schema.llm_usage import LLMAttempt

_quoted_table_name = f'"{document_table_name}"'
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_engine() -> Engine:
    """Create the synchronous SQLAlchemy engine used for document metadata."""
    if not database_url:
        raise EnvironmentError("Missing DATABASE_URL for document persistence.")

    sync_url = make_url(database_url).set(drivername="postgresql+psycopg2")
    sync_query = dict(sync_url.query)
    options = sync_query.get("options", "")
    timezone_option = f"-c timezone={database_timezone}"
    if timezone_option not in options:
        sync_query["options"] = f"{options} {timezone_option}".strip()
    sync_url = sync_url.set(query=sync_query)
    return create_engine(
        sync_url,
        connect_args={"connect_timeout": 5},
        pool_timeout=5,
        pool_pre_ping=True,
    )


def get_document_engine() -> Engine:
    """Return the shared engine for document and query-history persistence."""
    return _get_engine()


def _ensure_table() -> None:
    """Create the upload table on first use without requiring a separate migration."""
    statement = f"""
        CREATE TABLE IF NOT EXISTS {_quoted_table_name} (
            document_id VARCHAR(36) PRIMARY KEY,
            user_id TEXT NOT NULL,
            content_hash VARCHAR(64) NOT NULL,
            filename TEXT NOT NULL,
            content_type TEXT NOT NULL,
            file_data BYTEA NOT NULL,
            status TEXT NOT NULL,
            active_status BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            size_bytes BIGINT NOT NULL,
            chunks_created INTEGER NOT NULL DEFAULT 0,
            content_types JSONB NOT NULL DEFAULT '{{}}',
            image_captions_generated INTEGER NOT NULL DEFAULT 0,
            embeddings_generated INTEGER NOT NULL DEFAULT 0,
            llm_attempts JSONB NOT NULL DEFAULT '[]'::JSONB
        )
    """
    with _get_engine().begin() as connection:
        connection.exec_driver_sql(statement)
        connection.exec_driver_sql(
            f"ALTER TABLE {_quoted_table_name} "
            "ADD COLUMN IF NOT EXISTS active_status BOOLEAN NOT NULL DEFAULT TRUE"
        )
        connection.exec_driver_sql(
            f"ALTER TABLE {_quoted_table_name} "
            "ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP WITH TIME ZONE "
            "NOT NULL DEFAULT CURRENT_TIMESTAMP"
        )

        connection.exec_driver_sql(
            f"ALTER TABLE {_quoted_table_name} "
            "ADD COLUMN IF NOT EXISTS llm_attempts JSONB NOT NULL DEFAULT '[]'::JSONB"
        )

        for constraint in inspect(connection).get_unique_constraints(
            document_table_name
        ):
            if constraint.get("column_names") == ["user_id", "content_hash"]:
                constraint_name = connection.dialect.identifier_preparer.quote(
                    constraint["name"]
                )
                connection.exec_driver_sql(
                    f"ALTER TABLE {_quoted_table_name} "
                    f"DROP CONSTRAINT IF EXISTS {constraint_name}"
                )

        index_name = f"{document_table_name[:40]}_active_user_hash_uidx"
        quoted_index_name = connection.dialect.identifier_preparer.quote(index_name)
        connection.exec_driver_sql(
            f"CREATE UNIQUE INDEX IF NOT EXISTS {quoted_index_name} "
            f"ON {_quoted_table_name} (user_id, content_hash) "
            "WHERE active_status IS TRUE"
        )


def _decode_content_types(value: Any) -> dict[str, int]:
    if isinstance(value, str):
        return json.loads(value)
    return value or {}


def reserve_document(
    *,
    document_id: str,
    user_id: str,
    content_hash: str,
    filename: str,
    content_type: str,
    file_data: bytes,
) -> tuple[bool, bool, dict[str, Any], list[str]]:
    """Reserve a new upload or create a new active version for a failed upload."""
    _ensure_table()
    insert_statement = text(
        f"""
        INSERT INTO {_quoted_table_name} (
            document_id, user_id, content_hash, filename, content_type,
            file_data, status, size_bytes
        ) VALUES (
            :document_id, :user_id, :content_hash, :filename, :content_type,
            :file_data, 'processing', :size_bytes
        )
        ON CONFLICT (user_id, content_hash)
        WHERE active_status IS TRUE
        DO NOTHING
        """
    )
    select_statement = text(
        f"""
        SELECT document_id, filename, content_type, status, size_bytes,
               chunks_created, content_types, image_captions_generated,
               embeddings_generated, active_status, created_at, updated_at
        FROM {_quoted_table_name}
        WHERE user_id = :user_id
          AND content_hash = :content_hash
          AND active_status IS TRUE
        FOR UPDATE
        """
    )
    history_statement = text(
        f"""
        SELECT document_id
        FROM {_quoted_table_name}
        WHERE user_id = :user_id AND content_hash = :content_hash
        ORDER BY created_at, document_id
        """
    )
    deactivate_statement = text(
        f"""
        UPDATE {_quoted_table_name}
        SET active_status = FALSE, updated_at = CURRENT_TIMESTAMP
        WHERE document_id = :document_id
          AND status = 'failed'
          AND active_status IS TRUE
        """
    )
    with _get_engine().begin() as connection:
        insert_parameters = {
            "document_id": document_id,
            "user_id": user_id,
            "content_hash": content_hash,
            "filename": filename,
            "content_type": content_type,
            "file_data": file_data,
            "size_bytes": len(file_data),
        }
        result = connection.execute(insert_statement, insert_parameters)
        inserted = result.rowcount == 1
        retry = False
        previous_document_ids: list[str] = []
        if inserted:
            row = connection.execute(
                select_statement,
                {"user_id": user_id, "content_hash": content_hash},
            ).mappings().one()
        else:
            row = connection.execute(
                select_statement,
                {"user_id": user_id, "content_hash": content_hash},
            ).mappings().one()
            retry = row["status"] == "failed"
        if retry:
            previous_document_ids = [
                history_row["document_id"]
                for history_row in connection.execute(
                    history_statement,
                    {"user_id": user_id, "content_hash": content_hash},
                ).mappings()
            ]
            deactivate_result = connection.execute(
                deactivate_statement, {"document_id": row["document_id"]}
            )
            if deactivate_result.rowcount != 1:
                raise LookupError(
                    f"Failed document {row['document_id']} could not be archived for retry."
                )
            retry_result = connection.execute(insert_statement, insert_parameters)
            if retry_result.rowcount != 1:
                raise LookupError(
                    f"Failed document {row['document_id']} could not be replaced for retry."
                )
            row = connection.execute(
                select_statement,
                {"user_id": user_id, "content_hash": content_hash},
            ).mappings().one()

    document = dict(row)
    document["content_types"] = _decode_content_types(document["content_types"])
    reserved = inserted or retry
    if inserted:
        logger.info(
            "Persisted document in table %s: document_id=%s user_id=%s status=processing",
            document_table_name,
            document_id,
            user_id,
        )
    elif retry:
        logger.info(
            "Retrying failed document in table %s: document_id=%s user_id=%s",
            document_table_name,
            document["document_id"],
            user_id,
        )
    return reserved, retry, document, previous_document_ids


def mark_document_processed(
    document_id: str, result: dict[str, Any], *, llm_attempts: list[LLMAttempt],
) -> None:
    """Persist successful ingestion statistics."""
    _ensure_table()
    statement = text(
        f"""
        UPDATE {_quoted_table_name}
        SET status = 'processed',
            chunks_created = :chunks_created,
            content_types = :content_types,
            image_captions_generated = :image_captions_generated,
            embeddings_generated = :embeddings_generated,
            llm_attempts = CAST(:llm_attempts AS JSONB),
            updated_at = CURRENT_TIMESTAMP
        WHERE document_id = :document_id AND active_status IS TRUE
        """
    )
    with _get_engine().begin() as connection:
        update_result = connection.execute(
            statement,
            {
                "document_id": document_id,
                "chunks_created": result["chunks_created"],
                "content_types": json.dumps(result["content_types"]),
                "image_captions_generated": result["image_captions_generated"],
                "embeddings_generated": result["embeddings_generated"],
                "llm_attempts": _serialize_attempts(llm_attempts),
            },
        )
        if update_result.rowcount != 1:
            raise LookupError(f"Uploaded document {document_id} was not found.")
    logger.info(
        "Updated document in table %s: document_id=%s status=processed",
        document_table_name,
        document_id,
    )


def _serialize_attempts(attempts: list[LLMAttempt]) -> str:
    return json.dumps([attempt.model_dump(mode="json") for attempt in attempts])


def mark_document_failed(document_id: str, *, llm_attempts: list[LLMAttempt]) -> None:
    """Mark a reserved document as failed so it can be safely retried later."""
    _ensure_table()
    statement = text(
        f"UPDATE {_quoted_table_name} "
        "SET status = 'failed', llm_attempts = CAST(:llm_attempts AS JSONB), "
        "updated_at = CURRENT_TIMESTAMP "
        "WHERE document_id = :document_id AND active_status IS TRUE"
    )
    with _get_engine().begin() as connection:
        update_result = connection.execute(
            statement, {"document_id": document_id, "llm_attempts": _serialize_attempts(llm_attempts)}
        )
        if update_result.rowcount != 1:
            raise LookupError(f"Active uploaded document {document_id} was not found.")
    logger.info(
        "Updated document in table %s: document_id=%s status=failed",
        document_table_name,
        document_id,
    )


def list_user_documents(
    user_id: str,
    *,
    status: str | None = None,
    filename: str | None = None,
    content_type: str | None = None,
    created_at_from: date | None = None,
    created_at_to: date | None = None,
    limit: int = 10,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Return a paginated set of a user's upload metadata matching the filters."""
    _ensure_table()
    conditions = ["user_id = :user_id"]
    parameters: dict[str, Any] = {
        "user_id": user_id,
        "limit": limit,
        "offset": offset,
    }
    if status is not None:
        conditions.append("status = :status")
        parameters["status"] = status
    else:
        # Failed uploads remain stored so the same file can be retried, but
        # they are not part of the user's normal document-library listing.
        conditions.append("status <> 'failed'")
    if filename is not None:
        conditions.append("filename ILIKE :filename")
        parameters["filename"] = f"%{filename}%"
    if content_type is not None:
        conditions.append("content_type = :content_type")
        parameters["content_type"] = content_type
    if created_at_from is not None:
        conditions.append("CAST(created_at AS DATE) >= :created_at_from")
        parameters["created_at_from"] = created_at_from
    if created_at_to is not None:
        conditions.append("CAST(created_at AS DATE) <= :created_at_to")
        parameters["created_at_to"] = created_at_to

    statement = text(
        f"""
        SELECT document_id, filename, content_type, status, active_status,
               created_at, updated_at,
               size_bytes, chunks_created, content_types,
               image_captions_generated, embeddings_generated
        FROM {_quoted_table_name}
        WHERE {" AND ".join(conditions)}
        ORDER BY created_at DESC, document_id DESC
        LIMIT :limit OFFSET :offset
        """
    )
    with _get_engine().connect() as connection:
        documents = [
            dict(row)
            for row in connection.execute(statement, parameters).mappings()
        ]
    for document in documents:
        document["content_types"] = _decode_content_types(document["content_types"])
    return documents


def get_latest_processed_user_document(user_id: str) -> dict[str, Any] | None:
    """Return the newest active, processed upload without loading its file data."""
    _ensure_table()
    statement = text(
        f"""
        SELECT document_id, filename, chunks_created
        FROM {_quoted_table_name}
        WHERE user_id = :user_id
          AND active_status IS TRUE
          AND status = 'processed'
        ORDER BY created_at DESC, document_id DESC
        LIMIT 1
        """
    )
    with _get_engine().connect() as connection:
        row = connection.execute(
            statement,
            {"user_id": user_id},
        ).mappings().first()
    return dict(row) if row else None


def has_searchable_user_documents(
    user_id: str,
    *,
    document_ids: list[str] | None = None,
    document_id: str | None = None,
) -> bool:
    """Check for active processed documents that actually have embedded chunks."""
    _ensure_table()
    conditions = [
        "user_id = :user_id",
        "active_status IS TRUE",
        "status = 'processed'",
        "chunks_created > 0",
        "embeddings_generated > 0",
    ]
    parameters: dict[str, Any] = {"user_id": user_id}
    if document_id is not None:
        conditions.append("document_id = :document_id")
        parameters["document_id"] = document_id
    elif document_ids:
        conditions.append("document_id IN :document_ids")
        parameters["document_ids"] = document_ids
    statement = text(
        f"SELECT EXISTS (SELECT 1 FROM {_quoted_table_name} "
        f"WHERE {' AND '.join(conditions)})"
    )
    if document_ids and document_id is None:
        statement = statement.bindparams(bindparam("document_ids", expanding=True))
    with _get_engine().connect() as connection:
        return bool(connection.execute(statement, parameters).scalar())


def get_selectable_user_documents(
    user_id: str,
    document_ids: list[str],
) -> dict[str, str]:
    """Return requested active, processed document IDs and filenames."""
    if not document_ids:
        return {}
    _ensure_table()
    statement = text(
        f"""
        SELECT document_id, filename FROM {_quoted_table_name}
        WHERE user_id = :user_id AND active_status IS TRUE
          AND status = 'processed' AND document_id IN :document_ids
        """
    ).bindparams(bindparam("document_ids", expanding=True))
    with _get_engine().connect() as connection:
        rows = connection.execute(
            statement,
            {"user_id": user_id, "document_ids": document_ids},
        ).mappings()
        return {
            str(row["document_id"]): str(row["filename"])
            for row in rows
        }


def get_user_document(user_id: str, document_id: str) -> dict[str, Any] | None:
    """Return a user's document bytes and metadata, or None when not owned."""
    _ensure_table()
    statement = text(
        f"""
        SELECT filename, content_type, file_data
        FROM {_quoted_table_name}
        WHERE user_id = :user_id AND document_id = :document_id
        """
    )
    with _get_engine().connect() as connection:
        row = connection.execute(
            statement,
            {"user_id": user_id, "document_id": document_id},
        ).mappings().first()
    return dict(row) if row is not None else None
