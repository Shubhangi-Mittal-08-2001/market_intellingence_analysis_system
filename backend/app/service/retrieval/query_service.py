"""Orchestrate retrieval and grounded answer generation for query endpoints."""

import logging
from typing import Any
from uuid import uuid4

from app.schema.retrieval import (
    RAGQueryRequest,
    RAGQueryResponse,
    RetrievedEvidence,
    SourceCitation,
)
from app.service.retrieval.answer_service import generate_answer
from app.service.query_management.errors import QueryLogPersistenceError
from app.service.query_management.repository import (
    begin_query_log,
    complete_query_log,
    fail_query_log,
)
from app.service.retrieval.retrieval_service import retrieve

logger = logging.getLogger(__name__)
_MAX_SOURCE_EXCERPT_CHARACTERS = 1200


def execute_query(request: RAGQueryRequest, user_id: str) -> RAGQueryResponse:
    """Run retrieval and answer services and shape the API response."""
    query_id = uuid4()
    session_id = request.session_id
    begin_query_log(
        query_id=query_id,
        session_id=session_id,
        user_id=user_id,
        query=request.query,
        top_k=request.top_k,
    )
    try:
        plan, evidence = retrieve(
            query=request.query,
            user_id=user_id,
            top_k=request.top_k,
        )
        generated = generate_answer(plan.normalized_query, evidence)
        sources = [
            _source_citation(index, item)
            for index, item in enumerate(evidence, start=1)
        ]
        source_reference_count = len(
            {
                reference
                for item in evidence
                for reference in item.source_references
            }
        )
        response = RAGQueryResponse(
            query_id=query_id,
            session_id=session_id,
            query=request.query,
            normalized_query=plan.normalized_query,
            answer=generated.answer,
            evidence_sufficient=generated.evidence_sufficient,
            sources=sources,
            retrieval_plan=plan,
        )
        complete_query_log(
            query_id=query_id,
            session_id=session_id,
            user_id=user_id,
            response=response,
        )
        logger.info(
            "RAG request completed query_id=%s session_id=%s retrieval_count=%d "
            "source_count=%d source_reference_count=%d evidence_sufficient=%s.",
            query_id,
            session_id,
            len(evidence),
            len(sources),
            source_reference_count,
            generated.evidence_sufficient,
        )
        return response
    except Exception as error:
        error_stage = getattr(error, "stage", "processing")
        try:
            fail_query_log(
                query_id=query_id,
                session_id=session_id,
                user_id=user_id,
                error_stage=str(error_stage),
            )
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
        source=evidence.source,
        source_references=list(dict.fromkeys(evidence.source_references)),
        page_number=_page_number(metadata),
        content_type=(
            str(metadata["content_type"])
            if metadata.get("content_type") is not None
            else None
        ),
        metadata=metadata,
        excerpt=evidence.text[:_MAX_SOURCE_EXCERPT_CHARACTERS],
        retrieval_methods=evidence.retrieval_methods,
    )


def _page_number(metadata: dict[str, Any]) -> int | None:
    page_number = metadata.get("page_number")
    if isinstance(page_number, int):
        return page_number
    page = metadata.get("page")
    if isinstance(page, int):
        return page + 1
    return None
