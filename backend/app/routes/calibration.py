"""API routes for evaluator calibration and human reviews."""

from typing import Any, Dict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from app.routes.query_management_errors import raise_query_management_error
from app.schema.evaluation import (
    EvaluationReviewContext,
    EvaluationCalibrationReport,
    HumanEvaluationReview,
    HumanEvaluationReviewResponse,
    PendingEvaluationReview,
)
from app.security.security import get_authenticated_user
from app.service.evaluation.calibration_service import (
    build_evaluation_calibration_report,
)
from app.service.query_management.errors import QueryManagementPersistenceError
from app.service.query_management.repository import (
    get_evaluation_review_context,
    list_human_evaluation_samples,
    list_pending_human_evaluation_reviews,
    save_human_evaluation_review,
)

router = APIRouter()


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
        raise_query_management_error(error)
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
        raise_query_management_error(error)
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
        raise_query_management_error(error)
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
        raise_query_management_error(error)
    return [PendingEvaluationReview.model_validate(row) for row in rows]
