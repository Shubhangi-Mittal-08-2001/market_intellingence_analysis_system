"""Persistence for uploaded documents and their ingestion status."""

from functools import lru_cache
import json
import logging
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url

from app.config.settings import database_url, document_table_name

_quoted_table_name = f'"{document_table_name}"'
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_engine() -> Engine:
    """Create the synchronous SQLAlchemy engine used for document metadata."""
    if not database_url:
        raise EnvironmentError("Missing DATABASE_URL for document persistence.")

    sync_url = make_url(database_url).set(drivername="postgresql+psycopg2")
    return create_engine(sync_url)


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
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            size_bytes BIGINT NOT NULL,
            chunks_created INTEGER NOT NULL DEFAULT 0,
            content_types JSONB NOT NULL DEFAULT '{{}}',
            image_captions_generated INTEGER NOT NULL DEFAULT 0,
            embeddings_generated INTEGER NOT NULL DEFAULT 0,
            UNIQUE (user_id, content_hash)
        )
    """
    with _get_engine().begin() as connection:
        connection.exec_driver_sql(statement)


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
) -> tuple[bool, dict[str, Any]]:
    """Atomically register a new upload or return the existing matching document."""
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
        ON CONFLICT (user_id, content_hash) DO NOTHING
        """
    )
    select_statement = text(
        f"""
        SELECT document_id, filename, content_type, status, size_bytes,
               chunks_created, content_types, image_captions_generated,
               embeddings_generated
        FROM {_quoted_table_name}
        WHERE user_id = :user_id AND content_hash = :content_hash
        """
    )
    with _get_engine().begin() as connection:
        result = connection.execute(
            insert_statement,
            {
                "document_id": document_id,
                "user_id": user_id,
                "content_hash": content_hash,
                "filename": filename,
                "content_type": content_type,
                "file_data": file_data,
                "size_bytes": len(file_data),
            },
        )
        row = connection.execute(
            select_statement,
            {"user_id": user_id, "content_hash": content_hash},
        ).mappings().one()

    document = dict(row)
    document["content_types"] = _decode_content_types(document["content_types"])
    created = result.rowcount == 1
    if created:
        logger.info(
            "Persisted document in table %s: document_id=%s user_id=%s status=processing",
            document_table_name,
            document_id,
            user_id,
        )
    return created, document


def mark_document_processed(document_id: str, result: dict[str, Any]) -> None:
    """Persist successful ingestion statistics."""
    _ensure_table()
    statement = text(
        f"""
        UPDATE {_quoted_table_name}
        SET status = 'processed',
            chunks_created = :chunks_created,
            content_types = :content_types,
            image_captions_generated = :image_captions_generated,
            embeddings_generated = :embeddings_generated
        WHERE document_id = :document_id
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
            },
        )
        if update_result.rowcount != 1:
            raise LookupError(f"Uploaded document {document_id} was not found.")
    logger.info(
        "Updated document in table %s: document_id=%s status=processed",
        document_table_name,
        document_id,
    )


def mark_document_failed(document_id: str) -> None:
    """Mark a reserved document as failed so a duplicate cannot re-index it."""
    _ensure_table()
    statement = text(
        f"UPDATE {_quoted_table_name} SET status = 'failed' "
        "WHERE document_id = :document_id"
    )
    with _get_engine().begin() as connection:
        update_result = connection.execute(
            statement, {"document_id": document_id}
        )
    if update_result.rowcount == 1:
        logger.info(
            "Updated document in table %s: document_id=%s status=failed",
            document_table_name,
            document_id,
        )


def list_user_documents(user_id: str) -> list[dict[str, Any]]:
    """Return upload metadata belonging only to the requested user."""
    _ensure_table()
    statement = text(
        f"""
        SELECT document_id, filename, content_type, status, created_at,
               size_bytes, chunks_created, content_types,
               image_captions_generated, embeddings_generated
        FROM {_quoted_table_name}
        WHERE user_id = :user_id
        ORDER BY created_at DESC, document_id DESC
        """
    )
    with _get_engine().connect() as connection:
        documents = [
            dict(row)
            for row in connection.execute(
                statement, {"user_id": user_id}
            ).mappings()
        ]
    for document in documents:
        document["content_types"] = _decode_content_types(document["content_types"])
    return documents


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
