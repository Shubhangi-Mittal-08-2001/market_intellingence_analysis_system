"""API route for document-grounded retrieval queries."""

import logging
from typing import Any, Dict, NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from app.schema.query_history import QueryHistoryDetail, QueryHistorySummary
from app.schema.retrieval import RAGQueryRequest, RAGQueryResponse
from app.security.security import get_authenticated_user
from app.service.query_management.errors import (
    QueryManagementPersistenceError,
    QuerySessionNotFoundError,
)
from app.service.query_management.repository import get_query_log, list_query_logs
from app.service.retrieval.errors import InvalidQueryError, RetrievalPipelineError
from app.service.retrieval.query_service import execute_query

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/query", response_model=RAGQueryResponse, tags=["Retrieval"])
async def query_documents(
    request: RAGQueryRequest,
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> RAGQueryResponse:
    """Return a grounded answer with citations from the user's documents."""
    logger.info(
        "RAG request started query_length=%d top_k=%d.",
        len(request.query),
        request.top_k,
    )
    try:
        return await run_in_threadpool(
            execute_query,
            request,
            str(current_user.get("user_id", "anonymous")),
        )
    except InvalidQueryError as error:
        raise HTTPException(
            status_code=422,
            detail=error.public_message,
        ) from error
    except QuerySessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=error.public_message) from error
    except QueryManagementPersistenceError as error:
        _raise_query_management_error(error)
    except RetrievalPipelineError as error:
        logger.error(
            "RAG request failed stage=%s error_type=%s.",
            error.stage,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=502,
            detail=error.public_message,
        ) from error


@router.get(
    "/queries",
    response_model=list[QueryHistorySummary],
    tags=["Query History"],
)
async def list_queries(
    session_id: UUID | None = None,
    limit: int = Query(default=10, ge=1, le=20),
    offset: int = Query(default=0, ge=0),
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> list[QueryHistorySummary]:
    """List the current user's queries, optionally limited to one chat session."""
    user_id = str(current_user.get("user_id", "anonymous"))
    if current_user.get("role") == "anonymous" and session_id is None:
        raise HTTPException(
            status_code=422,
            detail="session_id is required when authentication is disabled.",
        )
    try:
        rows = await run_in_threadpool(
            list_query_logs,
            user_id=user_id,
            session_id=session_id,
            limit=limit,
            offset=offset,
        )
    except QueryManagementPersistenceError as error:
        _raise_query_management_error(error)
    return [QueryHistorySummary.model_validate(row) for row in rows]


@router.get(
    "/queries/{query_id}",
    response_model=QueryHistoryDetail,
    tags=["Query History"],
)
async def view_query(
    query_id: UUID,
    session_id: UUID | None = None,
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> QueryHistoryDetail:
    """Return one query only if it belongs to the current user."""
    user_id = str(current_user.get("user_id", "anonymous"))
    if current_user.get("role") == "anonymous" and session_id is None:
        raise HTTPException(
            status_code=422,
            detail="session_id is required when authentication is disabled.",
        )
    try:
        row = await run_in_threadpool(
            get_query_log,
            query_id=query_id,
            user_id=user_id,
            session_id=session_id,
        )
    except QueryManagementPersistenceError as error:
        _raise_query_management_error(error)
    if row is None:
        raise HTTPException(status_code=404, detail="Query not found.")
    return QueryHistoryDetail.model_validate(row)


def _raise_query_management_error(
    error: QueryManagementPersistenceError,
) -> NoReturn:
    logger.error(
        "Query history request failed stage=%s error_type=%s.",
        error.stage,
        type(error).__name__,
    )
    raise HTTPException(status_code=502, detail=error.public_message) from error
