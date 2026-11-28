"""API route for document-grounded retrieval queries."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Dict
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute

from app.guardrails.query import QueryGuardrailError
from app.guardrails.responses import guard_response
from app.routes.query_management_errors import raise_query_management_error
from app.schema.query_history import QueryHistoryDetail, QueryHistorySummary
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
    get_query_log,
    list_query_logs,
)
from app.service.retrieval.errors import (
    InvalidDocumentSelectionError,
    InvalidQueryError,
    RetrievalPipelineError,
)
from app.service.retrieval.session_summary import store_completed_turn_summary
from app.service.retrieval.query_progress import QueryStage, progress_listener, tool_options_listener
from app.service.retrieval.query_service import execute_query
from app.observability.tracing import (
    observation,
    request_id_context,
    update_current_observation,
    update_request_observation,
)

class GuardedQueryRoute(APIRoute):
    """Keep query validation errors from echoing submitted values."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as error:
                errors = error.errors()
                if any(item["type"] == "json_invalid" for item in errors):
                    message = "Send your question as valid JSON."
                elif any(item["loc"] == ("body", "query") for item in errors):
                    message = "Enter a question of up to 4,000 characters using readable text."
                else:
                    message = "Check the request fields and use a valid chat session ID."
                request.state.guardrail_rejection = message
                raise HTTPException(status_code=422, detail=message) from None
            except QueryGuardrailError as error:
                detail = str(error)
                request.state.guardrail_rejection = detail
                raise HTTPException(status_code=error.status_code, detail=detail) from None

        return handle


router = APIRouter(route_class=GuardedQueryRoute)
logger = logging.getLogger(__name__)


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
    http_response: Response,
    background_tasks: BackgroundTasks,
    current_user: Dict[str, Any] = Depends(get_authenticated_query_user),
) -> RAGQueryResponse | RAGHandoffResponse:
    """Return a grounded answer or a pending-review response without answer text."""
    trace_input = {
        "method": "POST",
        "route": "/query",
        "request_id": request_id_context.get(),
        "session_id": str(request.session_id),
        "top_k": request.top_k,
        "query_characters": len(request.query),
        "document_ids": [str(value) for value in request.document_ids],
    }
    update_request_observation(input=trace_input)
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
            user_id = str(current_user.get("user_id", "anonymous"))
            result = await run_in_threadpool(
                execute_query,
                request,
                user_id,
                user_email,
            )
            http_response.status_code = (
                200
                if result.answer_status in {
                    "ready", "clarification", "out_of_scope", "no_evidence"
                }
                else 202
                if result.answer_status == "pending_human_review"
                else 503
            )
            model_usage = result.model_dump(
                mode="json", include={"llm_provider", "llm_model", "llm_attempts"},
            )
            update_request_observation(output={
                "query_id": str(result.query_id),
                "answer_status": result.answer_status,
                "evidence_status": result.evidence_status,
                "citation_count": len(result.citations),
                "llm_provider": result.llm_provider or "none",
                "llm_model": result.llm_model or "none",
                "llm_attempt_count": len(result.llm_attempts),
            })
            if span is not None:
                span.update(
                    output={
                        **model_usage,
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
                        "retrieval_summary": result.retrieval_summary.model_dump(
                            mode="json"
                        ),
                    }
                )
            if result.answer_status in {
                "pending_human_review", "handoff_notification_failed"
            }:
                evaluation = result.evaluation
                return guard_response(RAGHandoffResponse(
                    query_id=result.query_id,
                    session_id=result.session_id,
                    query=result.query,
                    answer_status=result.answer_status,
                    llm_provider=result.llm_provider,
                    llm_model=result.llm_model,
                    llm_attempts=result.llm_attempts,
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
                ))
            if result.answer_status == "ready" and result.answer:
                background_tasks.add_task(
                    store_completed_turn_summary,
                    session_id=result.session_id,
                    user_id=user_id,
                    query_id=result.query_id,
                    query=result.query,
                    answer=result.answer,
                )
            return result
        except QueryGuardrailError as error:
            update_current_observation(
                output={"status_code": error.status_code, "detail": str(error)}
            )
            raise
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
            raise_query_management_error(error)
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
            logger.error(
                "RAG request failed unexpectedly request_id=%s error_type=%s.",
                request_id_context.get(),
                type(error).__name__,
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    "We couldn't complete your answer right now. "
                    "Please try again."
                ),
            ) from error


@router.post(
    "/query/stream",
    tags=["Retrieval"],
    response_class=StreamingResponse,
    responses={200: {"content": {"application/x-ndjson": {"schema": {"type": "string"}}}}},
)
async def stream_query(
    request: RAGQueryRequest,
    current_user: Dict[str, Any] = Depends(get_authenticated_query_user),
) -> StreamingResponse:
    """Stream public milestones followed by the same guarded query result."""
    async def events():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        def report(stage: QueryStage) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "stage", "stage": stage})

        def report_options(options: list[QueryStage]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "tool_options", "options": options})

        async def execute():
            background_tasks = BackgroundTasks()
            listener = progress_listener.set(report)
            options_listener = tool_options_listener.set(report_options)
            try:
                result = await query_documents(
                    request, Response(), background_tasks, current_user,
                )
                terminal = {"type": "result", "data": result.model_dump(mode="json")}
            except QueryGuardrailError as error:
                terminal = {"type": "error", "message": str(error)}
            except HTTPException as error:
                terminal = {"type": "error", "message": error.detail}
            except Exception:
                logger.exception("Could not produce streamed query response.")
                terminal = {
                    "type": "error",
                    "message": "We couldn't complete your answer right now. Please try again.",
                }
            finally:
                tool_options_listener.reset(options_listener)
                progress_listener.reset(listener)
            queue.put_nowait(terminal)
            # Keep summary persistence with the query even if the stream closes early.
            try:
                await background_tasks()
            except Exception:
                logger.exception("Could not finish streamed query background work.")

        worker = asyncio.create_task(execute())
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=15)
            except TimeoutError:
                yield '{"type":"heartbeat"}\n'
                continue
            yield json.dumps(event) + "\n"
            if event["type"] in {"result", "error"}:
                await asyncio.shield(worker)
                break

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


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
            raise_query_management_error(error)
        result = await run_in_threadpool(
            lambda: [guard_response(QueryHistorySummary.model_validate(row)) for row in rows]
        )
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
            raise_query_management_error(error)
        if row is None:
            if span is not None:
                span.update(output={"found": False})
            raise HTTPException(status_code=404, detail="Query not found.")
        result = await run_in_threadpool(
            lambda: guard_response(QueryHistoryDetail.model_validate(row))
        )
        if span is not None:
            span.update(output={"found": True, "query_id": str(query_id)})
        return result
