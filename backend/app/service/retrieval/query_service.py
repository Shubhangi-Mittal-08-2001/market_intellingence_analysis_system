"""Orchestrate retrieval and grounded answer generation for query endpoints."""

import logging
from time import perf_counter
from typing import Any
from uuid import uuid4

from app.observability.tracing import observation
from app.schema.retrieval import (
    QueryActionPlan,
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
from app.service.retrieval.query_engines import evidence_trace_details
from app.service.orchestration.query_orchestrator import run_orchestration

logger = logging.getLogger(__name__)
_MAX_SOURCE_EXCERPT_CHARACTERS = 1200


def execute_query(request: RAGQueryRequest, user_id: str) -> RAGQueryResponse:
    """Run retrieval and answer services and shape the API response."""
    started_at = perf_counter()
    query_id = uuid4()
    session_id = request.session_id
    logger.info(
        "RAG processing started query_id=%s session_id=%s top_k=%d.",
        query_id,
        session_id,
        request.top_k,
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
                retrieval_methods=plan.retrieval_methods,
                retrieved_evidence_count=len(evidence),
                cited_evidence_count=len(citations),
            ),
            action_plan=QueryActionPlan(
                query_type=plan.query_type,
                retrieval_methods=plan.retrieval_methods,
                reason=plan.reason,
                execution_steps=plan.execution_plan,
                routing_pattern=orchestration.routing_pattern,
                agents_called=list(
                    dict.fromkeys(
                        finding["agent"]
                        for finding in orchestration.agent_findings
                        if isinstance(finding.get("agent"), str)
                    )
                ),
            ),
        )
        with observation(
            "query.history.complete",
            input={
                "query_id": str(query_id),
                "session_id": str(session_id),
            },
        ) as span:
            complete_query_log(
                query_id=query_id,
                session_id=session_id,
                user_id=user_id,
                response=response,
                orchestration=orchestration,
            )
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
        document_id=evidence.document_id,
        node_id=evidence.node_id,
        source_name=evidence.source,
        source_references=list(dict.fromkeys(evidence.source_references)),
        source_tables=list(metadata.get("tables", [])),
        source_columns=list(
            dict.fromkeys(
                metadata.get("source_columns")
                or ([metadata["source_column"]] if metadata.get("source_column") else [])
            )
        ),
        page_number=_page_number(metadata),
        content_type=(
            str(metadata["content_type"])
            if metadata.get("content_type") is not None
            else None
        ),
        evidence_origin=(
            "external"
            if metadata.get("evidence_origin") == "external"
            else "internal"
        ),
        publication_date=(
            str(metadata["publication_date"])
            if metadata.get("publication_date") is not None
            else None
        ),
        retrieval_timestamp=metadata.get("retrieval_timestamp"),
        evidence_type=metadata.get("evidence_type"),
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
