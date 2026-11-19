"""API route for document-grounded retrieval queries."""

import logging
from typing import Any, Dict, NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from app.schema.query_history import QueryHistoryDetail, QueryHistorySummary
from app.schema.retrieval import (
    RAGQueryApiResponse,
    RAGQueryRequest,
)
from app.security.security import get_authenticated_user
from app.service.query_management.errors import (
    QueryManagementPersistenceError,
    QuerySessionNotFoundError,
)
from app.service.query_management.repository import get_query_log, list_query_logs
from app.service.retrieval.errors import InvalidQueryError, RetrievalPipelineError
from app.service.retrieval.query_service import execute_query
from app.observability.tracing import (
    observation,
    request_id_context,
    update_current_observation,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/query", response_model=RAGQueryApiResponse, tags=["Retrieval"])
async def query_documents(
    request: RAGQueryRequest,
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> RAGQueryApiResponse:
    """Return a grounded answer with citations from the user's documents."""
    trace_input = {
        "method": "POST",
        "route": "/query",
        "request_id": request_id_context.get(),
        "query": request.query,
        "session_id": str(request.session_id),
        "top_k": request.top_k,
    }
    update_current_observation(input=trace_input)
    with observation(
        "api.query.execute",
        input=trace_input,
        metadata={"user_role": current_user.get("role", "unknown")},
    ) as span:
        logger.info(
            "RAG request accepted session_id=%s top_k=%d.",
            request.session_id,
            request.top_k,
        )
        logger.debug("RAG query received query_length=%d.", len(request.query))
        try:
            response = await run_in_threadpool(
                execute_query,
                request,
                str(current_user.get("user_id", "anonymous")),
            )
            if span is not None:
                span.update(
                    output={
                        "query_id": str(response.query_id),
                        "query": response.query,
                        "answer": response.answer,
                        "citations": [
                            {
                                "citation_id": citation.citation_id,
                                "document_id": citation.document_id,
                                "node_id": citation.node_id,
                                "page_number": citation.page_number,
                                "source_name": citation.source_name,
                            }
                            for citation in response.citations
                        ],
                        "citation_count": len(response.citations),
                        "evidence_status": response.evidence_status,
                        "external_verification_status": (
                            response.external_verification_status
                        ),
                        "retrieval_summary": response.retrieval_summary.model_dump(
                            mode="json"
                        ),
                    }
                )
            return RAGQueryApiResponse(
                query_id=response.query_id,
                answer=response.answer,
                plan=response.action_plan,
                citations=[
                    {
                        "citation_id": citation.citation_id,
                        "source_name": citation.source_name,
                        "source_references": citation.source_references,
                        "page_number": citation.page_number,
                        "evidence_origin": citation.evidence_origin,
                        "publication_date": citation.publication_date,
                        "evidence_type": citation.evidence_type,
                        "excerpt": citation.excerpt,
                    }
                    for citation in response.citations
                ],
                evidence_status=response.evidence_status,
                external_verification_status=(
                    response.external_verification_status
                ),
            )
        except InvalidQueryError as error:
            raise HTTPException(
                status_code=422,
                detail=error.public_message,
            ) from error
        except QuerySessionNotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail=error.public_message,
            ) from error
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
    with observation(
        "api.query_history.list",
        input={
            "session_filter_present": session_id is not None,
            "limit": limit,
            "offset": offset,
        },
    ) as span:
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
        result = [QueryHistorySummary.model_validate(row) for row in rows]
        if span is not None:
            span.update(output={"query_count": len(result)})
        return result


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
    with observation(
        "api.query_history.view",
        input={
            "query_id": str(query_id),
            "session_filter_present": session_id is not None,
        },
    ) as span:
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
            if span is not None:
                span.update(output={"found": False})
            raise HTTPException(status_code=404, detail="Query not found.")
        result = QueryHistoryDetail.model_validate(row)
        if span is not None:
            span.update(output={"found": True, "query_id": str(query_id)})
        return result


def _raise_query_management_error(
    error: QueryManagementPersistenceError,
) -> NoReturn:
    logger.error(
        "Query history request failed stage=%s error_type=%s.",
        error.stage,
        type(error).__name__,
    )
    raise HTTPException(status_code=502, detail=error.public_message) from error
