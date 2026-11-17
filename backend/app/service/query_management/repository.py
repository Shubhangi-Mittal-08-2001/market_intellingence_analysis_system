"""Persist user- and session-scoped query history for future memory features."""

import hashlib
import json
import logging
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.sql.elements import TextClause

from app.config.settings import query_table_name
from app.schema.retrieval import RAGQueryResponse
from app.service.document_management.repository import get_document_engine
from app.service.query_management.errors import QueryLogPersistenceError
from app.service.query_management.session_repository import touch_query_session

logger = logging.getLogger(__name__)


def begin_query_log(
    *,
    query_id: UUID,
    session_id: UUID,
    user_id: str,
    query: str,
    top_k: int,
) -> None:
    """Create a durable record before retrieval so failed queries are retained."""
    touch_query_session(session_id=session_id, user_id=user_id)
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    statement = text(
        f"""
        INSERT INTO {quoted_table} (
            query_id, session_id, user_id, query_text, top_k, status
        ) VALUES (
            :query_id, :session_id, :user_id, :query_text, :top_k, 'started'
        )
        """
    )
    try:
        with engine.begin() as connection:
            connection.execute(
                statement,
                {
                    "query_id": query_id,
                    "session_id": session_id,
                    "user_id": user_id,
                    "query_text": query,
                    "top_k": top_k,
                },
            )
    except SQLAlchemyError as error:
        logger.error(
            "Could not create query history record query_id=%s error_type=%s.",
            query_id,
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error

    logger.info(
        "Created query history record query_id=%s session_id=%s.",
        query_id,
        session_id,
    )


def complete_query_log(
    *,
    query_id: UUID,
    session_id: UUID,
    user_id: str,
    response: RAGQueryResponse,
) -> None:
    """Store the routing plan, answer, and cited source data for future memory."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    statement = text(
        f"""
        UPDATE {quoted_table}
        SET normalized_query = :normalized_query,
            query_type = :query_type,
            retrieval_methods = CAST(:retrieval_methods AS JSONB),
            retrieval_plan = CAST(:retrieval_plan AS JSONB),
            answer = :answer,
            evidence_sufficient = :evidence_sufficient,
            sources = CAST(:sources AS JSONB),
            status = 'completed',
            error_stage = NULL,
            completed_at = CURRENT_TIMESTAMP
        WHERE query_id = :query_id
          AND session_id = :session_id
          AND user_id = :user_id
          AND status = 'started'
        """
    )
    parameters = {
        "query_id": query_id,
        "session_id": session_id,
        "user_id": user_id,
        "normalized_query": response.normalized_query,
        "query_type": response.retrieval_plan.query_type,
        "retrieval_methods": json.dumps(
            response.retrieval_plan.retrieval_methods
        ),
        "retrieval_plan": json.dumps(
            response.retrieval_plan.model_dump(mode="json")
        ),
        "answer": response.answer,
        "evidence_sufficient": response.evidence_sufficient,
        "sources": json.dumps(
            [source.model_dump(mode="json") for source in response.sources]
        ),
    }
    _update_query_log(
        engine,
        statement,
        parameters,
        query_id=query_id,
        session_id=session_id,
    )


def fail_query_log(
    *,
    query_id: UUID,
    session_id: UUID,
    user_id: str,
    error_stage: str,
) -> None:
    """Mark a failed query without persisting provider or database error text."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    statement = text(
        f"""
        UPDATE {quoted_table}
        SET status = 'failed',
            error_stage = :error_stage,
            completed_at = CURRENT_TIMESTAMP
        WHERE query_id = :query_id
          AND session_id = :session_id
          AND user_id = :user_id
          AND status = 'started'
        """
    )
    _update_query_log(
        engine,
        statement,
        {
            "query_id": query_id,
            "session_id": session_id,
            "user_id": user_id,
            "error_stage": error_stage[:100],
        },
        query_id=query_id,
        session_id=session_id,
    )


def list_query_logs(
    *,
    user_id: str,
    session_id: UUID | None,
    limit: int,
    offset: int,
) -> list[dict[str, Any]]:
    """List a user's query history, optionally narrowed to one chat session."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    conditions = ["user_id = :user_id"]
    parameters: dict[str, Any] = {
        "user_id": user_id,
        "limit": limit,
        "offset": offset,
    }
    if session_id is not None:
        conditions.append("session_id = :session_id")
        parameters["session_id"] = session_id

    statement = text(
        f"""
        SELECT query_id, session_id, query_text, normalized_query, query_type,
               answer, evidence_sufficient, status, error_stage, created_at,
               completed_at
        FROM {quoted_table}
        WHERE {" AND ".join(conditions)}
        ORDER BY created_at DESC, query_id DESC
        LIMIT :limit OFFSET :offset
        """
    )
    try:
        with engine.connect() as connection:
            rows = [
                dict(row)
                for row in connection.execute(statement, parameters).mappings()
            ]
    except SQLAlchemyError as error:
        logger.error(
            "Could not list query history error_type=%s.",
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error
    return [_normalize_query_row(row) for row in rows]


def get_query_log(
    *,
    query_id: UUID,
    user_id: str,
    session_id: UUID | None = None,
) -> dict[str, Any] | None:
    """Return one query record only when it belongs to the requesting user."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    conditions = ["query_id = :query_id", "user_id = :user_id"]
    parameters: dict[str, Any] = {
        "query_id": query_id,
        "user_id": user_id,
    }
    if session_id is not None:
        conditions.append("session_id = :session_id")
        parameters["session_id"] = session_id
    statement = text(
        f"""
        SELECT query_id, session_id, query_text, normalized_query, top_k,
               query_type, retrieval_methods, retrieval_plan, answer,
               evidence_sufficient, sources, status, error_stage, created_at,
               completed_at
        FROM {quoted_table}
        WHERE {" AND ".join(conditions)}
        """
    )
    try:
        with engine.connect() as connection:
            row = connection.execute(statement, parameters).mappings().first()
    except SQLAlchemyError as error:
        logger.error(
            "Could not retrieve query history query_id=%s error_type=%s.",
            query_id,
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error
    return _normalize_query_row(dict(row)) if row is not None else None


def _query_table() -> tuple[Engine, str]:
    try:
        engine = get_document_engine()
        quoted_table = engine.dialect.identifier_preparer.quote(query_table_name)
        return engine, quoted_table
    except (EnvironmentError, SQLAlchemyError) as error:
        logger.error(
            "Could not access query history database error_type=%s.",
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error


def _normalize_query_row(row: dict[str, Any]) -> dict[str, Any]:
    row["query"] = row.pop("query_text")
    for field, fallback in (
        ("retrieval_methods", []),
        ("retrieval_plan", None),
        ("sources", []),
    ):
        if field not in row:
            continue
        value = row.get(field)
        if isinstance(value, str):
            value = json.loads(value)
        row[field] = value if value is not None else fallback
    return row


def _ensure_query_log_table(engine: Engine, quoted_table: str) -> None:
    """Create the configured log table and a composite history lookup index."""
    index_digest = hashlib.sha256(query_table_name.encode("utf-8")).hexdigest()[:12]
    index_name = engine.dialect.identifier_preparer.quote(
        f"ix_query_history_{index_digest}"
    )
    statement = f"""
        CREATE TABLE IF NOT EXISTS {quoted_table} (
            query_id UUID PRIMARY KEY,
            session_id UUID NOT NULL,
            user_id TEXT NOT NULL,
            query_text TEXT NOT NULL,
            normalized_query TEXT,
            top_k SMALLINT NOT NULL CHECK (top_k BETWEEN 1 AND 20),
            query_type TEXT,
            retrieval_methods JSONB,
            retrieval_plan JSONB,
            answer TEXT,
            evidence_sufficient BOOLEAN,
            sources JSONB,
            status TEXT NOT NULL CHECK (
                status IN ('started', 'completed', 'failed')
            ),
            error_stage VARCHAR(100),
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMP WITH TIME ZONE
        )
    """
    # Future conversation-memory reads must always scope by both user and session.
    create_index = (
        f"CREATE INDEX IF NOT EXISTS {index_name} ON {quoted_table} "
        "(user_id, session_id, created_at, query_id)"
    )
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(statement)
            connection.exec_driver_sql(create_index)
    except SQLAlchemyError as error:
        logger.error(
            "Could not initialize query history table error_type=%s.",
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error


def _update_query_log(
    engine: Engine,
    statement: TextClause,
    parameters: dict[str, Any],
    *,
    query_id: UUID,
    session_id: UUID,
) -> None:
    try:
        with engine.begin() as connection:
            result = connection.execute(statement, parameters)
            if result.rowcount != 1:
                raise QueryLogPersistenceError()
    except QueryLogPersistenceError:
        raise
    except SQLAlchemyError as error:
        logger.error(
            "Could not update query history record query_id=%s error_type=%s.",
            query_id,
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error
    logger.info(
        "Updated query history record query_id=%s session_id=%s.",
        query_id,
        session_id,
    )
