"""API route for document-grounded retrieval queries."""

import logging
from typing import Any, Dict, NoReturn
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Response
from fastapi.concurrency import run_in_threadpool

from app.schema.query_history import QueryHistoryDetail, QueryHistorySummary
from app.schema.evaluation import (
    EvaluationReviewContext,
    EvaluationCalibrationReport,
    HumanEvaluationReview,
    HumanEvaluationReviewResponse,
    PendingEvaluationReview,
)
from app.schema.retrieval import (
    RAGHandoffResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)
from app.security.security import (
    get_authenticated_query_user,
    get_authenticated_user,
)
from app.service.query_management.errors import (
    QueryManagementPersistenceError,
    QuerySessionNotFoundError,
)
from app.service.query_management.repository import (
    get_evaluation_review_context,
    get_query_log,
    list_human_evaluation_samples,
    list_pending_human_evaluation_reviews,
    list_query_logs,
    save_human_evaluation_review,
)
from app.service.evaluation.calibration_service import (
    build_evaluation_calibration_report,
)
from app.service.retrieval.errors import (
    InvalidDocumentSelectionError,
    InvalidQueryError,
    RetrievalPipelineError,
)
from app.service.retrieval.query_service import execute_query
from app.observability.tracing import (
    observation,
    request_id_context,
    update_current_observation,
)

router = APIRouter()
logger = logging.getLogger(__name__)


def _require_evaluation_reviewer(current_user: Dict[str, Any]) -> None:
    """Limit human labels and calibration data to authenticated admins."""
    if current_user.get("role") != "admin":
        raise HTTPException(
            status_code=403,
            detail="Only an admin reviewer can submit or view evaluation calibration data.",
        )


@router.get(
    "/queries/{query_id}/evaluation-review",
    response_model=EvaluationReviewContext,
    tags=["Evaluation"],
)
async def get_query_evaluation_review_context(
    query_id: UUID,
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> EvaluationReviewContext:
    """Return the full answer/evidence bundle needed for human evaluation."""
    _require_evaluation_reviewer(current_user)
    try:
        row = await run_in_threadpool(
            get_evaluation_review_context,
            query_id=query_id,
        )
    except QueryManagementPersistenceError as error:
        _raise_query_management_error(error)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Completed evaluation not found for this query.",
        )
    return EvaluationReviewContext.model_validate(row)


@router.post(
    "/queries/{query_id}/evaluation-review",
    response_model=HumanEvaluationReviewResponse,
    tags=["Evaluation"],
)
async def review_query_evaluation(
    query_id: UUID,
    review: HumanEvaluationReview,
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> HumanEvaluationReviewResponse:
    """Save human score labels for a completed automated evaluation."""
    _require_evaluation_reviewer(current_user)
    try:
        saved = await run_in_threadpool(
            save_human_evaluation_review,
            query_id=query_id,
            reviewer_id=str(current_user.get("user_id", "unknown")),
            review=review.model_dump(mode="json", exclude_none=True),
        )
    except QueryManagementPersistenceError as error:
        _raise_query_management_error(error)
    if not saved:
        raise HTTPException(
            status_code=404,
            detail="Completed evaluation not found for this query.",
        )
    return HumanEvaluationReviewResponse(
        query_id=query_id,
        saved=True,
        review=review,
    )


@router.get(
    "/evaluation/calibration",
    response_model=EvaluationCalibrationReport,
    tags=["Evaluation"],
)
async def evaluation_calibration_report(
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> EvaluationCalibrationReport:
    """Compare automated evaluator scores against submitted human labels."""
    _require_evaluation_reviewer(current_user)
    try:
        samples = await run_in_threadpool(list_human_evaluation_samples)
    except QueryManagementPersistenceError as error:
        _raise_query_management_error(error)
    return build_evaluation_calibration_report(samples)


@router.get(
    "/evaluation/pending-reviews",
    response_model=list[PendingEvaluationReview],
    tags=["Evaluation"],
)
async def pending_evaluation_reviews(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: Dict[str, Any] = Depends(get_authenticated_user),
) -> list[PendingEvaluationReview]:
    """List unreviewed, human-triggered handoffs for administrator review."""
    _require_evaluation_reviewer(current_user)
    try:
        rows = await run_in_threadpool(
            list_pending_human_evaluation_reviews,
            limit=limit,
            offset=offset,
        )
    except QueryManagementPersistenceError as error:
        _raise_query_management_error(error)
    return [PendingEvaluationReview.model_validate(row) for row in rows]


@router.post(
    "/query",
    response_model=RAGQueryResponse | RAGHandoffResponse,
    responses={
        202: {
            "model": RAGHandoffResponse,
            "description": "Answer withheld pending human review.",
        },
        503: {
            "model": RAGHandoffResponse,
            "description": "Answer withheld because human handoff notification failed.",
        },
    },
    tags=["Retrieval"],
)
async def query_documents(
    request: RAGQueryRequest,
    background_tasks: BackgroundTasks,
    http_response: Response,
    current_user: Dict[str, Any] = Depends(get_authenticated_query_user),
) -> RAGQueryResponse | RAGHandoffResponse:
    """Return a grounded answer or a pending-review response without answer text."""
    trace_input = {
        "method": "POST",
        "route": "/query",
        "request_id": request_id_context.get(),
        "query": request.query,
        "session_id": str(request.session_id),
        "top_k": request.top_k,
        "document_ids": [str(value) for value in request.document_ids],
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
            user_email = current_user.get("email")
            if not isinstance(user_email, str) or user_email.casefold() in {
                "",
                "anonymous",
                "unknown",
                "none",
            }:
                user_email = None
            result = await run_in_threadpool(
                execute_query,
                request,
                str(current_user.get("user_id", "anonymous")),
                user_email,
            )
            # Session memory writes are temporarily disabled. Restore this block
            # to resume updating memory for ongoing session_id queries.
            # if result.answer_status in {
            #     "ready", "clarification", "out_of_scope", "no_evidence"
            # }:
            #     background_tasks.add_task(
            #         update_session_memory_after_response,
            #         request.session_id,
            #         str(current_user.get("user_id", "anonymous")),
            #         result.query_id,
            #     )
            http_response.status_code = (
                200
                if result.answer_status in {
                    "ready", "clarification", "out_of_scope", "no_evidence"
                }
                else 202
                if result.answer_status == "pending_human_review"
                else 503
            )
            if span is not None:
                span.update(
                    output={
                        "query_id": str(result.query_id),
                        "query": result.query,
                        "answer": result.answer,
                        "answer_status": result.answer_status,
                        "evaluation": (
                            result.evaluation.model_dump(mode="json")
                            if result.evaluation is not None
                            else None
                        ),
                        "citations": [
                            {
                                "citation_id": citation.citation_id,
                                "evidence_id": citation.evidence_id,
                                "page_number": citation.page_number,
                                "source_name": citation.source_name,
                                "original_url": citation.original_url,
                            }
                            for citation in result.citations
                        ],
                        "citation_count": len(result.citations),
                        "evidence_status": result.evidence_status,
                        "external_verification_status": (
                            result.external_verification_status
                        ),
                        "retrieval_summary": result.retrieval_summary.model_dump(
                            mode="json"
                        ),
                    }
                )
            if result.answer_status in {
                "pending_human_review", "handoff_notification_failed"
            }:
                evaluation = result.evaluation
                return RAGHandoffResponse(
                    query_id=result.query_id,
                    session_id=result.session_id,
                    query=result.query,
                    answer_status=result.answer_status,
                    handoff_reason=(
                        evaluation.handoff_reason
                        if evaluation and evaluation.handoff_reason
                        else "Answer requires human review."
                    ),
                    handoff_notification_status=(
                        evaluation.handoff_notification_status
                        if evaluation and evaluation.handoff_notification_status
                        else "failed"
                    ),
                )
            return result
        except InvalidQueryError as error:
            raise HTTPException(
                status_code=422,
                detail=error.public_message,
            ) from error
        except InvalidDocumentSelectionError as error:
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
        except Exception as error:
            logger.exception(
                "RAG request failed unexpectedly request_id=%s.",
                request_id_context.get(),
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    "We couldn't complete your answer right now. "
                    "Please try again."
                ),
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
