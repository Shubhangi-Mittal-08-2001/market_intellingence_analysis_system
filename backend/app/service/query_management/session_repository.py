"""Persist and validate user-owned query sessions."""

import hashlib
import json
import logging
from functools import lru_cache
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.config.settings import (
    query_session_memory_limit,
    query_session_table_name,
    query_table_name,
)
from app.guardrails.query import QueryGuardrailError, redact_text
from app.service.document_management.repository import get_document_engine
from app.service.query_management.errors import (
    QueryLogPersistenceError,
    QuerySessionNotFoundError,
    QuerySessionPersistenceError,
)
from app.service.query_budget import set_local_statement_timeout

logger = logging.getLogger(__name__)


def get_session_summary(*, session_id: UUID, user_id: str) -> str:
    """Read the recent summaries for an owned session."""
    engine, table = _session_table()
    _ensure_session_table(engine, table)
    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            turns = connection.execute(
                text(f"""
                    SELECT context_summary -> 'turns' FROM {table}
                    WHERE session_id = :session_id AND user_id = :user_id
                """),
                {"session_id": session_id, "user_id": user_id},
            ).scalar_one_or_none()
    except SQLAlchemyError as error:
        raise QuerySessionPersistenceError() from error
    recent_turns = (turns or [])[-query_session_memory_limit:]
    return "\n".join(turn["summary"] for turn in recent_turns)


def append_session_summary(
    *, session_id: UUID, user_id: str, query_id: UUID, summary: str,
) -> bool:
    """Append a bounded turn summary without losing concurrent updates."""
    engine, table = _session_table()
    _ensure_session_table(engine, table)
    owner = {"session_id": session_id, "user_id": user_id}
    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            row = connection.execute(
                text(f"""
                    SELECT context_summary -> 'turns' FROM {table}
                    WHERE session_id = :session_id AND user_id = :user_id
                    FOR UPDATE
                """),
                owner,
            ).first()
            if row is None:
                return False
            turns = row[0] or []
            if any(turn["query_id"] == str(query_id) for turn in turns):
                return True
            turns.append({"query_id": str(query_id), "summary": summary})
            connection.execute(
                text(f"""
                    UPDATE {table} SET context_summary = CAST(:summary AS JSONB)
                    WHERE session_id = :session_id AND user_id = :user_id
                """),
                {**owner, "summary": json.dumps({"turns": turns[-query_session_memory_limit:]})},
            )
        return True
    except SQLAlchemyError as error:
        raise QuerySessionPersistenceError() from error


def create_query_session(*, user_id: str) -> dict[str, Any]:
    """Create and persist a new session owned by the authenticated user."""
    engine, quoted_table = _session_table()
    _ensure_session_table(engine, quoted_table)
    session_id = uuid4()
    statement = text(
        f"""
        INSERT INTO {quoted_table} (session_id, user_id)
        VALUES (:session_id, :user_id)
        RETURNING session_id, created_at
        """
    )
    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            row = connection.execute(
                statement,
                {"session_id": session_id, "user_id": user_id},
            ).mappings().one()
    except SQLAlchemyError as error:
        logger.error(
            "Could not create query session session_id=%s error_type=%s.",
            session_id,
            type(error).__name__,
        )
        raise QuerySessionPersistenceError() from error

    logger.info("Created query session session_id=%s.", session_id)
    return dict(row)


def list_query_sessions(
    *,
    user_id: str | None,
    limit: int,
    offset: int,
) -> list[dict[str, Any]]:
    """List sessions for one user, or all sessions for an authorized admin."""
    from app.service.query_management.repository import initialize_query_history_storage

    engine, quoted_table = _session_table()
    query_table = engine.dialect.identifier_preparer.quote(query_table_name)
    conditions = []
    parameters: dict[str, Any] = {"limit": limit, "offset": offset}
    if user_id is not None:
        conditions.append("user_id = :user_id")
        parameters["user_id"] = user_id
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    statement = text(
        f"""
        SELECT page.*, (
            SELECT q.query_text
            FROM {query_table} q
            WHERE q.session_id = page.session_id AND q.user_id = page.user_id
            ORDER BY q.created_at ASC, q.query_id ASC
            LIMIT 1
        ) AS question_preview
        FROM (
            SELECT session_id, user_id, created_at, last_activity_at
            FROM {quoted_table}
            {where_clause}
            ORDER BY created_at DESC, session_id DESC
            LIMIT :limit OFFSET :offset
        ) page
        ORDER BY page.created_at DESC, page.session_id DESC
        """
    )
    try:
        initialize_query_history_storage()
        with engine.connect() as connection:
            rows = [
                dict(row)
                for row in connection.execute(statement, parameters).mappings()
            ]
        for row in rows:
            question = row["question_preview"]
            if question is not None:
                row["question_preview"] = redact_text(question).strip()[:160]
        return rows
    except (SQLAlchemyError, QueryGuardrailError, QueryLogPersistenceError) as error:
        logger.error(
            "Could not list query sessions error_type=%s.",
            type(error).__name__,
        )
        raise QuerySessionPersistenceError() from error


def touch_query_session(*, session_id: UUID, user_id: str) -> None:
    """Verify session ownership and update last activity before logging a query."""
    engine, quoted_table = _session_table()
    _ensure_session_table(engine, quoted_table)
    statement = text(
        f"""
        UPDATE {quoted_table}
        SET last_activity_at = CURRENT_TIMESTAMP
        WHERE session_id = :session_id AND user_id = :user_id
        RETURNING session_id
        """
    )
    try:
        with engine.begin() as connection:
            row = connection.execute(
                statement,
                {"session_id": session_id, "user_id": user_id},
            ).first()
            if row is None:
                raise QuerySessionNotFoundError()
    except SQLAlchemyError as error:
        cause = getattr(error, "orig", error)
        diagnostic = getattr(cause, "diag", None)
        sqlstate = getattr(cause, "sqlstate", None) or getattr(cause, "pgcode", None)
        cause_message = getattr(diagnostic, "message_primary", None) or str(cause)
        cause_message = " ".join(cause_message.split())[:240]
        logger.error(
            "Could not validate query session session_id=%s error_type=%s "
            "cause_type=%s sqlstate=%s cause_message=%r.",
            session_id,
            type(error).__name__,
            type(cause).__name__,
            sqlstate or "unavailable",
            cause_message,
        )
        raise QuerySessionPersistenceError() from error


def initialize_query_session_storage() -> None:
    """Create the query-session table before handling the first request."""
    engine, quoted_table = _session_table()
    _ensure_session_table(engine, quoted_table)


def _session_table() -> tuple[Engine, str]:
    try:
        engine = get_document_engine()
        quoted_table = engine.dialect.identifier_preparer.quote(
            query_session_table_name
        )
        return engine, quoted_table
    except (EnvironmentError, SQLAlchemyError) as error:
        logger.error(
            "Could not access query session database error_type=%s.",
            type(error).__name__,
        )
        raise QuerySessionPersistenceError() from error


@lru_cache(maxsize=32)
def _ensure_session_table(engine: Engine, quoted_table: str) -> None:
    """Create the session owner registry and per-user history index."""
    index_digest = hashlib.sha256(
        query_session_table_name.encode("utf-8")
    ).hexdigest()[:12]
    index_name = engine.dialect.identifier_preparer.quote(
        f"ix_query_sessions_user_{index_digest}"
    )
    statement = f"""
        CREATE TABLE IF NOT EXISTS {quoted_table} (
            session_id UUID PRIMARY KEY,
            user_id TEXT NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            last_activity_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            context_summary JSONB NOT NULL DEFAULT '{{}}'::JSONB
        )
    """
    add_context_summary = (
        f"ALTER TABLE {quoted_table} ADD COLUMN IF NOT EXISTS "
        "context_summary JSONB NOT NULL DEFAULT '{}'::JSONB"
    )
    create_index = (
        f"CREATE INDEX IF NOT EXISTS {index_name} ON {quoted_table} "
        "(user_id, created_at, session_id)"
    )
    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            connection.exec_driver_sql(statement)
            connection.exec_driver_sql(add_context_summary)
            connection.exec_driver_sql(create_index)
    except SQLAlchemyError as error:
        logger.error(
            "Could not initialize query session table error_type=%s.",
            type(error).__name__,
        )
        raise QuerySessionPersistenceError() from error
