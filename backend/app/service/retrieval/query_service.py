"""Orchestrate retrieval and grounded answer generation for query endpoints."""

import logging
from time import perf_counter
from typing import Any
from uuid import uuid4

from app.observability.tracing import observation
from app.schema.retrieval import (
    RAGQueryRequest,
    RAGQueryResponse,
    RetrievedEvidence,
    RetrievalSummary,
    SourceCitation,
)
from app.service.query_management.errors import QueryLogPersistenceError
from app.service.query_management.repository import (
    begin_query_log,
    complete_query_log,
    fail_query_log,
)
from app.service.query_budget import QUERY_DEADLINE_SECONDS, query_budget
from app.service.retrieval.query_engines import evidence_trace_details
from app.service.orchestration.query_orchestrator import run_orchestration

logger = logging.getLogger(__name__)
_MAX_SOURCE_EXCERPT_CHARACTERS = 1200


def execute_query(request: RAGQueryRequest, user_id: str) -> RAGQueryResponse:
    """Run retrieval and answer services and shape the API response."""
    with query_budget(QUERY_DEADLINE_SECONDS):
        return _execute_query(request, user_id)


def _execute_query(
    request: RAGQueryRequest,
    user_id: str,
) -> RAGQueryResponse:
    started_at = perf_counter()
    query_id = uuid4()
    session_id = request.session_id
    logger.info(
        "RAG processing started query_id=%s session_id=%s top_k=%d "
        "query_deadline_seconds=%.1f.",
        query_id,
        session_id,
        request.top_k,
        QUERY_DEADLINE_SECONDS,
    )
    with observation(
        "query.history.begin",
        input={
            "query_id": str(query_id),
            "session_id": str(session_id),
            "query": request.query,
            "top_k": request.top_k,
        },
    ) as span:
        begin_query_log(
            query_id=query_id,
            session_id=session_id,
            user_id=user_id,
            query=request.query,
            top_k=request.top_k,
        )
        if span is not None:
            span.update(output={"status": "started"})
    try:
        with observation(
            "query.retrieval",
            as_type="chain",
            input={
                "query_id": str(query_id),
                "session_id": str(session_id),
                "query": request.query,
                "top_k": request.top_k,
            },
        ) as span:
            orchestration = run_orchestration(
                query=request.query,
                user_id=user_id,
                top_k=request.top_k,
            )
            plan = orchestration.plan
            evidence = orchestration.evidence
            if span is not None:
                span.update(
                    output={
                        "normalized_query": plan.normalized_query,
                        "query_type": plan.query_type,
                        "retrieval_methods": plan.retrieval_methods,
                        "evidence_count": len(evidence),
                        "evidence": evidence_trace_details(evidence),
                        "routing_pattern": orchestration.routing_pattern,
                        "delegation_reason": orchestration.delegation_reason,
                        "specialist_tasks": orchestration.specialist_tasks,
                        "controlled_capabilities": (
                            orchestration.controlled_capabilities
                        ),
                        "agent_findings": orchestration.agent_findings,
                        "specialist_evidence_count": len(
                            orchestration.specialist_evidence
                        ),
                    }
                )
        with observation(
            "query.answer",
            as_type="chain",
            input={
                "query_id": str(query_id),
                "query": plan.normalized_query,
                "evidence_count": len(evidence),
                "evidence": evidence_trace_details(evidence),
            },
        ) as span:
            generated = orchestration.generated_answer
            if span is not None:
                span.update(
                    output={
                        "answer": generated.answer,
                        "evidence_sufficient": generated.evidence_sufficient,
                        "external_verification_status": (
                            generated.external_verification_status
                        ),
                        "citations": generated.citations,
                        "evidence_count": len(evidence),
                        "retrieval_summary": {
                            "query_type": plan.query_type,
                            "retrieval_methods": plan.retrieval_methods,
                            "retrieved_evidence_count": len(evidence),
                            "cited_evidence_count": len(
                                generated.citations
                            ),
                        },
                    }
                )
        cited_ids = set(generated.citations)
        citations = [
            _source_citation(index, item)
            for index, item in enumerate(
                evidence,
                start=1,
            )
            if f"S{index}" in cited_ids
        ]
        source_reference_count = len(
            {
                reference
                for citation in citations
                for reference in citation.source_references
            }
        )
        response = RAGQueryResponse(
            query_id=query_id,
            session_id=session_id,
            query=request.query,
            answer=generated.answer,
            evidence_status=(
                "sufficient"
                if generated.evidence_sufficient
                else "insufficient"
            ),
            external_verification_status=(
                generated.external_verification_status
            ),
            citations=citations,
            retrieval_summary=RetrievalSummary(
                query_type=plan.query_type,
                retrieval_methods=list(
                    dict.fromkeys(
                        [
                            *plan.retrieval_methods,
                            *(
                                method
                                for item in evidence
                                for method in item.retrieval_methods
                                if method == "mcp"
                            ),
                        ]
                    )
                ),
                retrieved_evidence_count=len(evidence),
                cited_evidence_count=len(citations),
            ),
        )
        with observation(
            "query.history.complete",
            input={
                "query_id": str(query_id),
                "session_id": str(session_id),
            },
        ) as span:
            try:
                complete_query_log(
                    query_id=query_id,
                    session_id=session_id,
                    user_id=user_id,
                    response=response,
                    orchestration=orchestration,
                )
            except QueryLogPersistenceError as persistence_error:
                logger.error(
                    "Answer generated but query history completion failed "
                    "query_id=%s error_type=%s.",
                    query_id,
                    type(persistence_error).__name__,
                )
                if span is not None:
                    span.update(
                        level="ERROR",
                        status_message="query_history_persistence_failed",
                        output={"status": "answer_returned_history_incomplete"},
                    )
            else:
                if span is not None:
                    span.update(output={"status": "completed"})
        logger.info(
            "RAG request completed query_id=%s session_id=%s "
            "retrieved_evidence_count=%d cited_evidence_count=%d "
            "source_reference_count=%d evidence_sufficient=%s elapsed_ms=%.1f.",
            query_id,
            session_id,
            len(evidence),
            len(citations),
            source_reference_count,
            generated.evidence_sufficient,
            (perf_counter() - started_at) * 1000,
        )
        return response
    except Exception as error:
        error_stage = getattr(error, "stage", "processing")
        logger.error(
            "RAG processing failed query_id=%s session_id=%s stage=%s "
            "error_type=%s elapsed_ms=%.1f.",
            query_id,
            session_id,
            error_stage,
            type(error).__name__,
            (perf_counter() - started_at) * 1000,
        )
        try:
            with observation(
                "query.history.fail",
                input={
                    "query_id": str(query_id),
                    "session_id": str(session_id),
                    "stage": str(error_stage),
                },
            ) as span:
                fail_query_log(
                    query_id=query_id,
                    session_id=session_id,
                    user_id=user_id,
                    error_stage=str(error_stage),
                )
                if span is not None:
                    span.update(output={"status": "failed"})
        except QueryLogPersistenceError as logging_error:
            logger.error(
                "Could not mark query history failed query_id=%s "
                "error_type=%s.",
                query_id,
                type(logging_error).__name__,
            )
        raise


def _source_citation(index: int, evidence: RetrievedEvidence) -> SourceCitation:
    metadata = {
        key: value
        for key, value in evidence.metadata.items()
        if not key.startswith("_") and key != "user_id"
    }
    return SourceCitation(
        citation_id=f"S{index}",
        evidence_id=evidence.evidence_id,
        source_name=evidence.source,
        source_references=list(dict.fromkeys(evidence.source_references)),
        original_url=(
            str(metadata.get("original_url"))
            if metadata.get("original_url") not in (None, "", "unavailable")
            else next(
                (
                    reference
                    for reference in evidence.source_references
                    if reference.startswith(("http://", "https://"))
                ),
                None,
            )
        ),
        publisher=(
            str(metadata["publisher"])
            if metadata.get("publisher") not in (None, "", "unavailable")
            else None
        ),
        publication_date=(
            str(metadata["publication_date"])
            if metadata.get("publication_date") not in (None, "", "unavailable")
            else None
        ),
        evidence_origin=metadata["evidence_origin"],
        evidence_type=metadata["evidence_type"],
        entity_identity_match_status=(
            str(metadata.get("entity_identity_match_status"))
            if metadata.get("evidence_origin") == "MCP"
            else None
        ),
        page_number=_page_number(metadata),
        excerpt=evidence.text[:_MAX_SOURCE_EXCERPT_CHARACTERS],
    )


def _page_number(metadata: dict[str, Any]) -> int | None:
    page_number = metadata.get("page_number")
    if isinstance(page_number, int):
        return page_number
    page = metadata.get("page")
    if isinstance(page, int):
        return page + 1
    return None
