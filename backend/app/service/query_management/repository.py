"""Persist user- and session-scoped query history for future memory features."""

import hashlib
import json
import logging
import math
from datetime import datetime
from functools import lru_cache
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.sql.elements import TextClause

from app.config.settings import (
    india_standard_timezone,
    llm_deployment,
    primary_llm_provider,
    query_execution_table_name,
    query_session_table_name,
    query_table_name,
)
from app.guardrails.query import redact_payload, redact_text
from app.schema.agent_orchestration import (
    QueryProcessingResult,
    agent_finding_trace_summary,
)
from app.schema.retrieval import RAGQueryResponse, RetrievedEvidence
from app.service.document_management.repository import get_document_engine
from app.service.query_management.errors import QueryLogPersistenceError
from app.service.query_management.session_repository import (
    _ensure_session_table,
    initialize_query_session_storage,
    touch_query_session,
)
from app.service.query_budget import set_local_statement_timeout

logger = logging.getLogger(__name__)


def _json_safe(value: Any) -> Any:
    """Normalize values that PostgreSQL JSONB does not accept as JSON."""
    if isinstance(value, str):
        return value.replace("\x00", "\uFFFD")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {
            key.replace("\x00", "\uFFFD")
            if isinstance(key, str)
            else str(key): _json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value


def _json_dumps(value: Any) -> str:
    """Serialize strict JSON after normalizing PostgreSQL-incompatible values."""
    normalized = json.loads(json.dumps(_json_safe(value), default=str, allow_nan=False))
    return json.dumps(redact_payload(normalized, redact_keys=True), allow_nan=False)


def initialize_query_history_storage() -> None:
    """Initialize query-history tables before the first request."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    initialize_query_session_storage()


def begin_query_log(
    *,
    query_id: UUID,
    session_id: UUID,
    user_id: str,
    query: str,
    top_k: int,
    document_ids: list[str] | None = None,
    document_selection: dict[str, Any] | None = None,
) -> None:
    """Create a durable record before retrieval so failed queries are retained."""
    touch_query_session(session_id=session_id, user_id=user_id)
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    statement = text(
        f"""
        INSERT INTO {quoted_table} (
            query_id, session_id, user_id, query_text, top_k, document_ids,
            document_selection,
            llm_provider, llm_model, status
        ) VALUES (
            :query_id, :session_id, :user_id, :query_text, :top_k,
            CAST(:document_ids AS JSONB), CAST(:document_selection AS JSONB),
            :llm_provider, :llm_model, 'started'
        )
        """
    )
    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            result = connection.execute(
                statement,
                {
                    "query_id": query_id,
                    "session_id": session_id,
                    "user_id": user_id,
                    "query_text": query,
                    "top_k": top_k,
                    "document_ids": json.dumps(document_ids or []),
                    "document_selection": (
                        json.dumps(document_selection)
                        if document_selection is not None
                        else None
                    ),
                    "llm_provider": primary_llm_provider,
                    "llm_model": llm_deployment,
                },
            )
            if result.rowcount != 1:
                logger.error(
                    "Query history insert affected row_count=%d query_id=%s "
                    "table=%s.",
                    result.rowcount,
                    query_id,
                    query_table_name,
                )
                raise QueryLogPersistenceError()
    except SQLAlchemyError as error:
        logger.error(
            "Could not create query history record query_id=%s table=%s "
            "error_type=%s.",
            query_id,
            query_table_name,
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error

    logger.info(
        "Created query history record query_id=%s session_id=%s table=%s.",
        query_id,
        session_id,
        query_table_name,
    )


def complete_query_log(
    *,
    query_id: UUID,
    session_id: UUID,
    user_id: str,
    response: RAGQueryResponse,
    processing: QueryProcessingResult,
    answer_for_review: str | None,
    human_handoff: dict[str, Any],
    conversation_context_used: dict[str, Any] | None = None,
) -> None:
    """Persist the answer first, then save query-scoped execution details."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    quoted_execution_table = engine.dialect.identifier_preparer.quote(
        query_execution_table_name
    )
    plan = processing.plan
    statement = text(
        f"""
        UPDATE {quoted_table}
        SET normalized_query = :normalized_query,
            query_type = :query_type,
            retrieval_methods = CAST(:retrieval_methods AS JSONB),
            retrieval_plan = CAST(:retrieval_plan AS JSONB),
            llm_provider = :llm_provider,
            llm_model = :llm_model,
            human_handoff = CAST(:human_handoff AS JSONB),
            answer = :answer,
            response_kind = :response_kind,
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
        "normalized_query": redact_text(plan.normalized_query),
        "query_type": plan.query_type,
        "retrieval_methods": _json_dumps(plan.retrieval_methods),
        "retrieval_plan": _json_dumps(plan.model_dump(mode="json")),
        "llm_provider": primary_llm_provider,
        "llm_model": llm_deployment,
        "human_handoff": _json_dumps(human_handoff),
        "answer": response.answer,
        "response_kind": (
            response.answer_status
            if response.answer_status in {
                "clarification", "out_of_scope", "temporarily_unavailable",
                "no_evidence"
            }
            else "handoff"
            if response.answer_status in {
                "pending_human_review", "handoff_notification_failed"
            }
            else "answer"
        ),
        "evidence_sufficient": response.evidence_status == "sufficient",
        "sources": _json_dumps(
            [citation.model_dump(mode="json") for citation in response.citations]
        ),
    }
    retrieved_evidence = _serialize_retrieved_evidence(
        processing.evidence,
        processing.specialist_evidence,
    )
    execution_data = {
        "retrieval_plan": _json_dumps(plan.model_dump(mode="json")),
        "retrieval_summary": _json_dumps(
            response.retrieval_summary.model_dump(mode="json")
        ),
        "retrieved_evidence": _json_dumps(retrieved_evidence),
        "orchestration": _json_dumps(
            {
                "delegation_reason": processing.delegation_reason,
                "specialist_tasks": processing.specialist_tasks,
                "agent_findings": [
                    agent_finding_trace_summary(finding)
                    for finding in processing.agent_findings
                ],
                "human_handoff": human_handoff,
                **(
                    {"conversation_context_used": conversation_context_used}
                    if conversation_context_used is not None
                    else {}
                ),
                "llm_provider": primary_llm_provider,
                "llm_model": llm_deployment,
                "answer_citation_ids": [
                    citation.citation_id for citation in response.citations
                ],
                "answer_evaluation": (
                    response.evaluation.model_dump(mode="json")
                    if response.evaluation is not None
                    else None
                ),
                "generated_answer_for_review": answer_for_review,
            },
        ),
        "answer_quality": (
            _json_dumps(processing.generated_answer.quality.model_dump(mode="json"))
            if processing.generated_answer.quality is not None
            else None
        ),
        "llm_provider": primary_llm_provider,
        "llm_model": llm_deployment,
            "human_handoff": _json_dumps(human_handoff),
    }
    execution_statement = text(
        f"""
        INSERT INTO {quoted_execution_table} (
            query_id, session_id, user_id, retrieval_plan, retrieval_summary,
            retrieved_evidence, orchestration, answer_quality,
            llm_provider, llm_model,
            human_handoff
        ) VALUES (
            :query_id, :session_id, :user_id,
            CAST(:retrieval_plan AS JSONB),
            CAST(:retrieval_summary AS JSONB),
            CAST(:retrieved_evidence AS JSONB),
            CAST(:orchestration AS JSONB),
            CAST(:answer_quality AS JSONB),
            :llm_provider, :llm_model,
            CAST(:human_handoff AS JSONB)
        )
        ON CONFLICT (query_id) DO UPDATE SET
            session_id = EXCLUDED.session_id,
            user_id = EXCLUDED.user_id,
            retrieval_plan = EXCLUDED.retrieval_plan,
            retrieval_summary = EXCLUDED.retrieval_summary,
            retrieved_evidence = EXCLUDED.retrieved_evidence,
            orchestration = EXCLUDED.orchestration,
            answer_quality = EXCLUDED.answer_quality,
            llm_provider = EXCLUDED.llm_provider,
            llm_model = EXCLUDED.llm_model,
            human_handoff = EXCLUDED.human_handoff
        """
    )
    execution_parameters = {
        "query_id": query_id,
        "session_id": session_id,
        "user_id": user_id,
        **execution_data,
    }
    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            result = connection.execute(statement, parameters)
            if result.rowcount != 1:
                logger.error(
                    "Query history completion affected row_count=%s "
                    "query_id=%s table=%s.",
                    result.rowcount,
                    query_id,
                    query_table_name,
                )
                raise QueryLogPersistenceError()
    except QueryLogPersistenceError:
        raise
    except SQLAlchemyError as error:
        logger.error(
            "Could not persist completed query answer query_id=%s "
            "table=%s error_type=%s.",
            query_id,
            query_table_name,
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error

    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            detail_result = connection.execute(
                execution_statement,
                execution_parameters,
            )
            if detail_result.rowcount != 1:
                logger.error(
                    "Query execution detail write affected row_count=%s "
                    "query_id=%s table=%s; completed answer remains persisted.",
                    detail_result.rowcount,
                    query_id,
                    query_execution_table_name,
                )
                return
    except SQLAlchemyError as error:
        original = error.orig
        diagnostic = getattr(original, "diag", None)
        sqlstate = (
            getattr(original, "sqlstate", None)
            or getattr(original, "pgcode", None)
        )
        database_message = (
            getattr(diagnostic, "message_primary", None)
            or str(original)
        )[:500]
        logger.error(
            "Could not persist query execution context query_id=%s "
            "table=%s error_type=%s sqlstate=%s database_message=%s; "
            "completed answer remains persisted.",
            query_id,
            query_execution_table_name,
            type(error).__name__,
            sqlstate or "unknown",
            database_message,
        )
        return
    logger.info(
        "Persisted query execution context query_id=%s session_id=%s "
        "table=%s retrieved_evidence_count=%d specialist_evidence_count=%d "
        "agent_count=%d.",
        query_id,
        session_id,
        query_execution_table_name,
        len(retrieved_evidence),
        len(processing.specialist_evidence),
        len(processing.agent_findings),
    )


def complete_nonretrieval_query_log(
    *,
    query_id: UUID,
    session_id: UUID,
    user_id: str,
    query: str,
    answer: str,
    response_kind: str,
) -> None:
    """Persist a clarification or scope response without fake retrieval data."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    statement = text(
        f"""
        UPDATE {quoted_table}
        SET answer = :answer,
            response_kind = :response_kind,
            normalized_query = :normalized_query,
            retrieval_methods = '[]'::JSONB,
            retrieval_plan = NULL,
            sources = '[]'::JSONB,
            evidence_sufficient = FALSE,
            status = 'completed',
            error_stage = NULL,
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
            "answer": answer,
            "response_kind": response_kind,
            "normalized_query": " ".join(query.split()).casefold()[:4000],
        },
        query_id=query_id,
        session_id=session_id,
    )


def get_session_context_bundle(
    *,
    session_id: UUID,
    user_id: str,
    limit: int = 3,
) -> dict[str, Any]:
    """Load compact memory and recent completed turns for one owned session."""
    engine, quoted_query_table = _query_table()
    _ensure_query_log_table(engine, quoted_query_table)
    quoted_session_table = engine.dialect.identifier_preparer.quote(
        query_session_table_name
    )
    _ensure_session_table(engine, quoted_session_table)
    with engine.connect() as connection:
        session_row = connection.execute(
            text(
                f"SELECT context_summary FROM {quoted_session_table} "
                "WHERE session_id = :session_id AND user_id = :user_id"
            ),
            {"session_id": session_id, "user_id": user_id},
        ).mappings().first()
        if session_row is None:
            return {"summary": {}, "recent_turns": []}
        rows = connection.execute(
            text(
                f"""
                SELECT query_id, query_text, answer, response_kind, sources
                FROM {quoted_query_table}
                WHERE session_id = :session_id AND user_id = :user_id
                  AND status = 'completed'
                ORDER BY created_at DESC, query_id DESC
                LIMIT :limit
                """
            ),
            {"session_id": session_id, "user_id": user_id, "limit": limit},
        ).mappings().all()
    return {
        "summary": _decode_json_object(session_row.get("context_summary")),
        "recent_turns": [
            _bounded_turn(row) for row in reversed(rows)
        ],
    }


def get_session_memory_update_data(
    *,
    session_id: UUID,
    user_id: str,
    query_id: UUID,
    limit: int = 8,
) -> dict[str, Any] | None:
    """Return recent turns only when the requested turn is the latest complete one."""
    engine, quoted_query_table = _query_table()
    _ensure_query_log_table(engine, quoted_query_table)
    quoted_session_table = engine.dialect.identifier_preparer.quote(
        query_session_table_name
    )
    _ensure_session_table(engine, quoted_session_table)
    with engine.connect() as connection:
        session_row = connection.execute(
            text(
                f"SELECT context_summary FROM {quoted_session_table} "
                "WHERE session_id = :session_id AND user_id = :user_id"
            ),
            {"session_id": session_id, "user_id": user_id},
        ).mappings().first()
        if session_row is None:
            return None
        rows = connection.execute(
            text(
                f"""
                SELECT query_id, query_text, answer, response_kind, sources
                FROM {quoted_query_table}
                WHERE session_id = :session_id AND user_id = :user_id
                  AND status = 'completed'
                ORDER BY created_at DESC, query_id DESC
                LIMIT :limit
                """
            ),
            {"session_id": session_id, "user_id": user_id, "limit": limit},
        ).mappings().all()
    if not rows or rows[0]["query_id"] != query_id:
        return None
    return {
        "summary": _decode_json_object(session_row.get("context_summary")),
        "turns": [_bounded_turn(row) for row in reversed(rows)],
    }


def save_session_context_summary(
    *,
    session_id: UUID,
    user_id: str,
    summary: dict[str, Any],
    expected_last_query_id: str | None,
) -> bool:
    """Update session memory optimistically, avoiding stale background writes."""
    engine = get_document_engine()
    quoted_session_table = engine.dialect.identifier_preparer.quote(
        query_session_table_name
    )
    _ensure_session_table(engine, quoted_session_table)
    statement = text(
        f"""
        UPDATE {quoted_session_table}
        SET context_summary = CAST(:summary AS JSONB)
        WHERE session_id = :session_id AND user_id = :user_id
          AND context_summary ->> 'last_query_id'
              IS NOT DISTINCT FROM :expected_last_query_id
        """
    )
    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            result = connection.execute(
                statement,
                {
                    "session_id": session_id,
                    "user_id": user_id,
                    "summary": json.dumps(summary),
                    "expected_last_query_id": expected_last_query_id,
                },
            )
    except SQLAlchemyError as error:
        logger.warning(
            "Could not save session memory session_id=%s error_type=%s.",
            session_id,
            type(error).__name__,
        )
        return False
    return result.rowcount == 1


def _bounded_turn(row: Any) -> dict[str, Any]:
    sources = _decode_json_list(row.get("sources"))
    return {
        "query_id": str(row["query_id"]),
        "query": str(row.get("query_text") or "")[:700],
        "answer": str(row.get("answer") or "")[:1200],
        "response_kind": str(row.get("response_kind") or "answer"),
        "sources": [
            {
                "citation_id": str(source.get("citation_id", ""))[:16],
                "source_name": str(source.get("source_name", ""))[:120],
            }
            for source in sources[:5]
            if isinstance(source, dict)
        ],
    }


def _decode_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def _decode_json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return []
        return decoded if isinstance(decoded, list) else []
    return []
    logger.info(
        "Updated query history record query_id=%s session_id=%s table=%s.",
        query_id,
        session_id,
        query_table_name,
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


def save_human_evaluation_review(
    *,
    query_id: UUID,
    reviewer_id: str,
    review: dict[str, Any],
) -> bool:
    """Persist reviewer labels against one completed query evaluation."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    quoted_execution_table = engine.dialect.identifier_preparer.quote(
        query_execution_table_name
    )
    statement = text(
        f"""
        UPDATE {quoted_execution_table}
        SET human_evaluation = CAST(:human_evaluation AS JSONB)
        WHERE query_id = :query_id
          AND orchestration ? 'answer_evaluation'
        """
    )
    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            result = connection.execute(
                statement,
                {
                    "query_id": query_id,
                    "human_evaluation": json.dumps(
                        {
                            **review,
                            "reviewer_id": reviewer_id,
                            "reviewed_at": datetime.now(
                                india_standard_timezone
                            ).isoformat(),
                        }
                    ),
                },
            )
        return result.rowcount == 1
    except SQLAlchemyError as error:
        logger.error(
            "Could not save human evaluation review query_id=%s "
            "error_type=%s.",
            query_id,
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error


def list_human_evaluation_samples() -> list[dict[str, Any]]:
    """Load automated evaluations paired with reviewer labels for calibration."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    quoted_execution_table = engine.dialect.identifier_preparer.quote(
        query_execution_table_name
    )
    statement = text(
        f"""
        SELECT orchestration -> 'answer_evaluation' AS automated,
               human_evaluation AS human
        FROM {quoted_execution_table}
        WHERE human_evaluation IS NOT NULL
          AND orchestration ? 'answer_evaluation'
        ORDER BY created_at
        """
    )
    try:
        with engine.connect() as connection:
            rows = [
                dict(row)
                for row in connection.execute(statement).mappings()
            ]
    except SQLAlchemyError as error:
        logger.error(
            "Could not load human evaluation samples error_type=%s.",
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error
    for row in rows:
        for key in ("automated", "human"):
            if isinstance(row.get(key), str):
                row[key] = json.loads(row[key])
    return rows


def list_pending_human_evaluation_reviews(
    *, limit: int, offset: int
) -> list[dict[str, Any]]:
    """List triggered handoffs that do not have an administrator review yet."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    quoted_execution_table = engine.dialect.identifier_preparer.quote(
        query_execution_table_name
    )
    statement = text(
        f"""
        SELECT q.query_id, q.session_id, q.user_id, q.query_text,
               q.created_at,
               q.human_handoff ->> 'reason' AS handoff_reason,
               q.human_handoff ->> 'priority' AS handoff_priority,
               q.human_handoff ->> 'notification_status' AS notification_status
        FROM {quoted_table} AS q
        JOIN {quoted_execution_table} AS x USING (query_id)
        WHERE q.human_handoff @> '{{\"triggered\": true}}'::JSONB
          AND x.human_evaluation IS NULL
          AND x.orchestration ? 'answer_evaluation'
        ORDER BY q.created_at ASC, q.query_id ASC
        LIMIT :limit OFFSET :offset
        """
    )
    try:
        with engine.connect() as connection:
            rows = [
                dict(row)
                for row in connection.execute(
                    statement, {"limit": limit, "offset": offset}
                ).mappings()
            ]
    except SQLAlchemyError as error:
        logger.error(
            "Could not list pending human evaluation reviews "
            "error_type=%s.",
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error
    for row in rows:
        row["query"] = row.pop("query_text")
    return rows


def get_evaluation_review_context(query_id: UUID) -> dict[str, Any] | None:
    """Return the full stored draft/evidence bundle for an authorized reviewer."""
    engine, quoted_table = _query_table()
    _ensure_query_log_table(engine, quoted_table)
    quoted_execution_table = engine.dialect.identifier_preparer.quote(
        query_execution_table_name
    )
    statement = text(
        f"""
        SELECT q.query_id, q.query_text,
               COALESCE(x.orchestration ->> 'generated_answer_for_review', q.answer)
                   AS generated_answer,
               x.retrieved_evidence,
               x.orchestration -> 'answer_evaluation' AS evaluation
        FROM {quoted_table} AS q
        JOIN {quoted_execution_table} AS x USING (query_id)
        WHERE q.query_id = :query_id
          AND x.orchestration ? 'answer_evaluation'
        """
    )
    try:
        with engine.connect() as connection:
            row = connection.execute(
                statement,
                {"query_id": query_id},
            ).mappings().first()
    except SQLAlchemyError as error:
        logger.error(
            "Could not load evaluation review context query_id=%s "
            "error_type=%s.",
            query_id,
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error
    if row is None:
        return None
    result = dict(row)
    result["query"] = result.pop("query_text")
    for field in ("retrieved_evidence", "evaluation"):
        if isinstance(result.get(field), str):
            result[field] = json.loads(result[field])
    return result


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
               document_ids, document_selection,
               llm_provider, llm_model, human_handoff, answer, response_kind,
               evidence_sufficient, status, error_stage, created_at,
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
               document_ids, document_selection,
               query_type, retrieval_methods, retrieval_plan, answer, response_kind,
               llm_provider, llm_model, human_handoff, evidence_sufficient,
               sources, status, error_stage, created_at, completed_at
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
    row.setdefault("response_kind", "answer")
    for field, fallback in (
        ("document_ids", []),
        ("document_selection", None),
        ("retrieval_methods", []),
        ("retrieval_plan", None),
        ("human_handoff", None),
        ("sources", []),
    ):
        if field not in row:
            continue
        value = row.get(field)
        if isinstance(value, str):
            value = json.loads(value)
        row[field] = value if value is not None else fallback
    return row


def _serialize_retrieved_evidence(
    phase1_evidence: list[RetrievedEvidence],
    specialist_evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    records_by_identity: dict[tuple[Any, ...], dict[str, Any]] = {}

    def add_record(record: dict[str, Any]) -> None:
        metadata = record.get("metadata") or {}
        stable_evidence_id = (
            metadata.get("evidence_id")
            or record.get("evidence_id")
            or "unavailable"
        )
        identity = (
            ("stable", stable_evidence_id)
            if stable_evidence_id != "unavailable"
            else (
                record.get("document_id"),
                record.get("node_id"),
                record.get("source_name"),
                record.get("text"),
            )
        )
        existing = records_by_identity.get(identity)
        if existing is not None:
            for field in (
                "retrieval_phases",
                "retrieved_by",
                "retrieval_methods",
                "source_references",
            ):
                for value in record.get(field, []):
                    if value not in existing[field]:
                        existing[field].append(value)
            return

        record.setdefault(
            "stable_evidence_id",
            stable_evidence_id,
        )
        record["evidence_id"] = f"R{len(records) + 1}"
        records.append(record)
        records_by_identity[identity] = record

    for evidence in phase1_evidence:
        metadata = {
            key: value
            for key, value in evidence.metadata.items()
            if not key.startswith("_") and key != "user_id"
        }
        add_record(
            {
                "retrieval_phases": ["phase1"],
                "retrieved_by": ["phase1_rag"],
                "text": evidence.text,
                "source_name": evidence.source,
                "document_id": evidence.document_id,
                "node_id": evidence.node_id,
                "source_references": list(evidence.source_references),
                "metadata": metadata,
                "retrieval_methods": list(evidence.retrieval_methods),
                "rrf_score": evidence.rrf_score,
            }
        )

    for evidence in specialist_evidence:
        record = dict(evidence)
        source_name = record.pop("source_name", None)
        if source_name is None:
            source_name = record.pop("source", "Uploaded document")
        else:
            record.pop("source", None)
        record["source_name"] = source_name
        retrieval_phase = record.pop("retrieval_phase", "specialist")
        record["retrieval_phases"] = [retrieval_phase]
        retriever = record.pop("retrieved_by", "specialist")
        record["retrieved_by"] = (
            list(retriever) if isinstance(retriever, list) else [retriever]
        )
        metadata = record.get("metadata", {})
        record["metadata"] = {
            key: value
            for key, value in metadata.items()
            if not key.startswith("_") and key != "user_id"
        }
        add_record(record)

    return records


@lru_cache(maxsize=32)
def _ensure_query_log_table(engine: Engine, quoted_table: str) -> None:
    """Create scoped query history and its foreign-keyed execution details."""
    index_digest = hashlib.sha256(query_table_name.encode("utf-8")).hexdigest()[:12]
    index_name = engine.dialect.identifier_preparer.quote(
        f"ix_query_history_{index_digest}"
    )
    quoted_execution_table = engine.dialect.identifier_preparer.quote(
        query_execution_table_name
    )
    execution_index_digest = hashlib.sha256(
        f"{query_table_name}:{query_execution_table_name}".encode("utf-8")
    ).hexdigest()[:12]
    execution_index_name = engine.dialect.identifier_preparer.quote(
        f"ix_query_execution_{execution_index_digest}"
    )
    statement = f"""
        CREATE TABLE IF NOT EXISTS {quoted_table} (
            query_id UUID PRIMARY KEY,
            session_id UUID NOT NULL,
            user_id TEXT NOT NULL,
            query_text TEXT NOT NULL,
            normalized_query TEXT,
            top_k SMALLINT NOT NULL CHECK (top_k BETWEEN 1 AND 20),
            document_ids JSONB NOT NULL DEFAULT '[]'::JSONB,
            document_selection JSONB,
            query_type TEXT,
            retrieval_methods JSONB,
            retrieval_plan JSONB,
            llm_provider TEXT,
            llm_model TEXT,
            human_handoff JSONB,
            answer TEXT,
            response_kind TEXT NOT NULL DEFAULT 'answer',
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
    execution_table_statement = f"""
        CREATE TABLE IF NOT EXISTS {quoted_execution_table} (
            query_id UUID PRIMARY KEY REFERENCES {quoted_table}(query_id)
                ON DELETE CASCADE,
            session_id UUID NOT NULL,
            user_id TEXT NOT NULL,
            retrieval_plan JSONB NOT NULL,
            retrieval_summary JSONB NOT NULL,
            retrieved_evidence JSONB NOT NULL,
            orchestration JSONB NOT NULL,
            answer_quality JSONB,
            llm_provider TEXT,
            llm_model TEXT,
            human_handoff JSONB,
            human_evaluation JSONB,
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """
    add_human_evaluation_column = (
        f"ALTER TABLE {quoted_execution_table} "
        "ADD COLUMN IF NOT EXISTS human_evaluation JSONB"
    )
    drop_external_verification_status_column = (
        f"ALTER TABLE {quoted_execution_table} "
        "DROP COLUMN IF EXISTS external_verification_status"
    )
    add_query_llm_provider_column = (
        f"ALTER TABLE {quoted_table} "
        "ADD COLUMN IF NOT EXISTS llm_provider TEXT"
    )
    add_query_llm_model_column = (
        f"ALTER TABLE {quoted_table} "
        "ADD COLUMN IF NOT EXISTS llm_model TEXT"
    )
    add_query_human_handoff_column = (
        f"ALTER TABLE {quoted_table} "
        "ADD COLUMN IF NOT EXISTS human_handoff JSONB"
    )
    add_query_document_ids_column = (
        f"ALTER TABLE {quoted_table} "
        "ADD COLUMN IF NOT EXISTS document_ids JSONB NOT NULL DEFAULT '[]'::JSONB"
    )
    add_query_document_selection_column = (
        f"ALTER TABLE {quoted_table} "
        "ADD COLUMN IF NOT EXISTS document_selection JSONB"
    )
    add_query_response_kind_column = (
        f"ALTER TABLE {quoted_table} "
        "ADD COLUMN IF NOT EXISTS response_kind TEXT NOT NULL DEFAULT 'answer'"
    )
    add_llm_provider_column = (
        f"ALTER TABLE {quoted_execution_table} "
        "ADD COLUMN IF NOT EXISTS llm_provider TEXT"
    )
    add_llm_model_column = (
        f"ALTER TABLE {quoted_execution_table} "
        "ADD COLUMN IF NOT EXISTS llm_model TEXT"
    )
    add_human_handoff_column = (
        f"ALTER TABLE {quoted_execution_table} "
        "ADD COLUMN IF NOT EXISTS human_handoff JSONB"
    )
    backfill_execution_human_handoff = f"""
        UPDATE {quoted_execution_table}
        SET human_handoff = orchestration -> 'human_handoff'
        WHERE human_handoff IS NULL
          AND orchestration ? 'human_handoff'
    """
    normalize_execution_human_handoff = f"""
        UPDATE {quoted_execution_table}
        SET human_handoff = '{{}}'::JSONB
        WHERE human_handoff IS NULL
    """
    set_execution_human_handoff_default = (
        f"ALTER TABLE {quoted_execution_table} "
        "ALTER COLUMN human_handoff SET DEFAULT '{}'::JSONB"
    )
    set_execution_human_handoff_not_null = (
        f"ALTER TABLE {quoted_execution_table} "
        "ALTER COLUMN human_handoff SET NOT NULL"
    )
    create_execution_index = (
        f"CREATE INDEX IF NOT EXISTS {execution_index_name} "
        f"ON {quoted_execution_table} "
        "(user_id, session_id, created_at, query_id)"
    )
    backfill_query_llm_fields = f"""
        UPDATE {quoted_table} AS history
        SET llm_provider = COALESCE(history.llm_provider, execution.llm_provider),
            llm_model = COALESCE(history.llm_model, execution.llm_model),
            human_handoff = COALESCE(history.human_handoff, execution.human_handoff)
        FROM {quoted_execution_table} AS execution
        WHERE history.query_id = execution.query_id
          AND (
              history.llm_provider IS NULL
              OR history.llm_model IS NULL
              OR history.human_handoff IS NULL
          )
    """
    try:
        with engine.begin() as connection:
            set_local_statement_timeout(connection)
            connection.exec_driver_sql(statement)
            connection.exec_driver_sql(add_query_llm_provider_column)
            connection.exec_driver_sql(add_query_llm_model_column)
            connection.exec_driver_sql(add_query_human_handoff_column)
            connection.exec_driver_sql(add_query_document_ids_column)
            connection.exec_driver_sql(add_query_document_selection_column)
            connection.exec_driver_sql(add_query_response_kind_column)
            connection.exec_driver_sql(create_index)
            connection.exec_driver_sql(execution_table_statement)
            connection.exec_driver_sql(drop_external_verification_status_column)
            connection.exec_driver_sql(add_human_evaluation_column)
            connection.exec_driver_sql(add_llm_provider_column)
            connection.exec_driver_sql(add_llm_model_column)
            connection.exec_driver_sql(add_human_handoff_column)
            connection.exec_driver_sql(backfill_execution_human_handoff)
            connection.exec_driver_sql(normalize_execution_human_handoff)
            connection.exec_driver_sql(set_execution_human_handoff_default)
            connection.exec_driver_sql(set_execution_human_handoff_not_null)
            connection.exec_driver_sql(backfill_query_llm_fields)
            connection.exec_driver_sql(create_execution_index)
    except SQLAlchemyError as error:
        logger.error(
            "Could not initialize query history tables history_table=%s "
            "execution_table=%s "
            "error_type=%s.",
            query_table_name,
            query_execution_table_name,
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
            set_local_statement_timeout(connection)
            result = connection.execute(statement, parameters)
            if result.rowcount != 1:
                logger.error(
                    "Query history update affected row_count=%d query_id=%s "
                    "table=%s.",
                    result.rowcount,
                    query_id,
                    query_table_name,
                )
                raise QueryLogPersistenceError()
    except QueryLogPersistenceError:
        raise
    except SQLAlchemyError as error:
        logger.error(
            "Could not update query history record query_id=%s table=%s "
            "error_type=%s.",
            query_id,
            query_table_name,
            type(error).__name__,
        )
        raise QueryLogPersistenceError() from error
    logger.info(
        "Updated query history record query_id=%s session_id=%s table=%s.",
        query_id,
        session_id,
        query_table_name,
    )
