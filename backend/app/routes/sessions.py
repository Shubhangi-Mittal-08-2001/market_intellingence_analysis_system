"""Authenticated APIs for creating and listing query sessions."""

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from app.schema.query_session import QuerySessionResponse, QuerySessionSummary
from app.security.security import get_authenticated_user
from app.service.query_management.errors import QueryManagementPersistenceError
from app.service.query_management.session_repository import (
    create_query_session,
    list_query_sessions,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post(
    "/sessions",
    response_model=QuerySessionResponse,
    status_code=201,
    tags=["Sessions"],
)
async def create_session(
    current_user: dict[str, Any] = Depends(get_authenticated_user),
) -> QuerySessionResponse:
    """Create a session ID and persist its authenticated owner."""
    user_id = str(current_user.get("user_id", "anonymous"))
    try:
        session = await run_in_threadpool(
            create_query_session,
            user_id=user_id,
        )
    except QueryManagementPersistenceError as error:
        _raise_session_error(error)
    return QuerySessionResponse.model_validate(session)


@router.get(
    "/sessions",
    response_model=list[QuerySessionSummary],
    tags=["Sessions"],
)
async def list_sessions(
    user_id: str | None = None,
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: dict[str, Any] = Depends(get_authenticated_user),
) -> list[QuerySessionSummary]:
    """List own sessions; admins may select a user or omit it to list all."""
    role = current_user.get("role")
    authenticated_user_id = str(current_user.get("user_id", "anonymous"))
    if role == "admin":
        selected_user_id = user_id
    elif role == "user":
        if user_id is not None and user_id != authenticated_user_id:
            raise HTTPException(
                status_code=403,
                detail="Users can only list their own sessions.",
            )
        selected_user_id = authenticated_user_id
    else:
        raise HTTPException(
            status_code=403,
            detail="Session listing requires an authenticated user.",
        )

    try:
        sessions = await run_in_threadpool(
            list_query_sessions,
            user_id=selected_user_id,
            limit=limit,
            offset=offset,
        )
    except QueryManagementPersistenceError as error:
        _raise_session_error(error)
    return [QuerySessionSummary.model_validate(row) for row in sessions]


def _raise_session_error(error: QueryManagementPersistenceError) -> None:
    logger.error(
        "Session API failed stage=%s error_type=%s.",
        error.stage,
        type(error).__name__,
    )
    raise HTTPException(status_code=502, detail=error.public_message) from error
