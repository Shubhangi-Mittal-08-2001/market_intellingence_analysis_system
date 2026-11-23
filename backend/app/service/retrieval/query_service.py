"""Orchestrate retrieval and grounded answer generation for query endpoints."""

import logging
from datetime import datetime
from time import perf_counter
from typing import Any
from uuid import uuid4

from app.config.settings import (
    india_standard_timezone,
    llm_deployment,
    primary_llm_provider,
)
from app.observability.tracing import observation
from app.observability.tracing import request_id_context, update_current_observation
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
    complete_nonretrieval_query_log,
    fail_query_log,
)
from app.service.document_management.repository import (
    get_selectable_user_documents,
    has_searchable_user_documents,
)
from app.service.retrieval.errors import InvalidDocumentSelectionError
from app.service.retrieval.query_processor import (
    is_database_source_request,
    is_document_source_request,
)
from app.service.query_budget import QUERY_DEADLINE_SECONDS, query_budget
from app.service.retrieval.query_engines import evidence_trace_details
from app.service.retrieval.conversation_memory import (
    load_session_context,
    route_conversation_query,
)
from app.service.orchestration.query_orchestrator import run_orchestration
from app.service.evaluation.answer_evaluation_service import evaluate_final_answer
from app.human_handoff.handoff_service import (
    evaluate_score,
    generate_handoff_reference_id,
    send_handoff_email,
)

logger = logging.getLogger(__name__)
_MAX_SOURCE_EXCERPT_CHARACTERS = 1200


def _handoff_priority(reason: str) -> str:
    """Mark missing evidence or failed faithfulness as urgent review cases."""
    if reason in {
        "retrieval returned no context",
        "faithfulness below threshold",
    }:
        return "high"
    return "normal"


def execute_query(
    request: RAGQueryRequest,
    user_id: str,
    user_email: str | None = None,
) -> RAGQueryResponse:
    """Run retrieval and answer services and shape the API response."""
    with query_budget(QUERY_DEADLINE_SECONDS):
        return _execute_query(request, user_id, user_email)


def _execute_query(
    request: RAGQueryRequest,
    user_id: str,
    user_email: str | None = None,
) -> RAGQueryResponse:
    started_at = perf_counter()
    query_id = uuid4()
    session_id = request.session_id
    selected_document_ids = [str(value) for value in request.document_ids]
    selected_document_names: dict[str, str] = {}
    if selected_document_ids:
        selected_document_names = get_selectable_user_documents(
            user_id,
            selected_document_ids,
        )
        if set(selected_document_names) != set(selected_document_ids):
            raise InvalidDocumentSelectionError()
    document_selection = {
        "scope": "selected" if selected_document_ids else "all",
        "documents": [
            {
                "document_id": document_id,
                "filename": selected_document_names[document_id],
            }
            for document_id in selected_document_ids
        ],
    }
    logger.info(
        "RAG processing started query_id=%s session_id=%s top_k=%d "
        "query_deadline_seconds=%.1f llm_provider=%s llm_model=%s.",
        query_id,
        session_id,
        request.top_k,
        QUERY_DEADLINE_SECONDS,
        primary_llm_provider,
        llm_deployment,
    )
    with observation(
        "query.history.begin",
        input={
            "query_id": str(query_id),
            "session_id": str(session_id),
            "query": request.query,
            "top_k": request.top_k,
            "document_ids": selected_document_ids,
            "document_selection": document_selection,
        },
    ) as span:
        begin_query_log(
            query_id=query_id,
            session_id=session_id,
            user_id=user_id,
            query=request.query,
            top_k=request.top_k,
            document_ids=selected_document_ids,
            document_selection=document_selection,
        )
        if span is not None:
            span.update(output={"status": "started"})
    try:
        context_bundle = load_session_context(session_id, user_id)
        intent = route_conversation_query(request.query, context_bundle)
        if intent.disposition in {"clarify", "out_of_scope"}:
            # The intent router uses "clarify" internally, while the public
            # response contract and persisted conversation history use
            # "clarification". Keep that vocabulary boundary explicit.
            response_kind = (
                "clarification"
                if intent.disposition == "clarify"
                else "out_of_scope"
            )
            assistant_message = intent.response or (
                "What market, company, product, or document are you asking about?"
            )
            response = RAGQueryResponse(
                query_id=query_id,
                session_id=session_id,
                query=request.query,
                answer=assistant_message,
                answer_status=response_kind,
                evidence_status="insufficient",
                citations=[],
                retrieval_summary=RetrievalSummary(
                    query_type=None,
                    retrieval_methods=[],
                    retrieved_evidence_count=0,
                    cited_evidence_count=0,
                ),
            )
            complete_nonretrieval_query_log(
                query_id=query_id,
                session_id=session_id,
                user_id=user_id,
                query=request.query,
                answer=assistant_message,
                response_kind=response_kind,
            )
            update_current_observation(
                output={
                    "answer_status": response_kind,
                    "answer": assistant_message,
                    "follow_up_context_used": intent.is_follow_up,
                }
            )
            logger.info(
                "Query answered before retrieval query_id=%s session_id=%s "
                "answer_status=%s follow_up=%s.",
                query_id,
                session_id,
                response_kind,
                intent.is_follow_up,
            )
            return response

        effective_query = intent.resolved_query or request.query
        conversation_context_used = (
            {
                "is_follow_up": True,
                "resolved_query": effective_query,
                "context_query_ids": [
                    turn.get("query_id")
                    for turn in context_bundle.get("recent_turns", [])[-3:]
                    if turn.get("query_id")
                ],
            }
            if intent.is_follow_up
            else None
        )
        if (
            is_document_source_request(request.query)
            and not is_database_source_request(request.query)
            and not has_searchable_user_documents(
                user_id,
                document_ids=selected_document_ids or None,
            )
        ):
            no_documents_message = (
                "I couldn't find any uploaded documents that have been "
                "processed and indexed for this account. Upload and process "
                "the relevant research documents, then ask again."
            )
            no_documents_response = RAGQueryResponse(
                query_id=query_id,
                session_id=session_id,
                query=request.query,
                answer=no_documents_message,
                answer_status="no_evidence",
                evidence_status="insufficient",
                citations=[],
                retrieval_summary=RetrievalSummary(
                    query_type=None,
                    retrieval_methods=[],
                    retrieved_evidence_count=0,
                    cited_evidence_count=0,
                ),
            )
            complete_nonretrieval_query_log(
                query_id=query_id,
                session_id=session_id,
                user_id=user_id,
                query=request.query,
                answer=no_documents_message,
                response_kind="no_evidence",
            )
            update_current_observation(
                output={
                    "answer_status": "no_evidence",
                    "answer": no_documents_message,
                    "follow_up_context_used": intent.is_follow_up,
                    "retrieval_skipped_reason": "no_searchable_user_documents",
                }
            )
            logger.info(
                "Document-only request answered before orchestration because "
                "the user has no searchable documents query_id=%s "
                "session_id=%s follow_up=%s.",
                query_id,
                session_id,
                intent.is_follow_up,
            )
            return no_documents_response

        with observation(
            "query.retrieval",
            as_type="chain",
            input={
                "query_id": str(query_id),
                "session_id": str(session_id),
                "query": effective_query,
                "top_k": request.top_k,
                "document_ids": selected_document_ids,
                "document_selection": document_selection,
            },
        ) as span:
            orchestration = run_orchestration(
                query=effective_query,
                user_id=user_id,
                top_k=request.top_k,
                document_ids=selected_document_ids,
                query_id=str(query_id),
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
        if not evidence:
            no_evidence_message = (
                "I couldn't find relevant evidence for that request in the "
                "available market data or indexed research. Try naming the "
                "company, market, or time period more specifically. If you're "
                "asking about your own material, upload and process the relevant "
                "documents, then ask again."
            )
            no_evidence_response = RAGQueryResponse(
                query_id=query_id,
                session_id=session_id,
                query=request.query,
                answer=no_evidence_message,
                answer_status="no_evidence",
                evidence_status="insufficient",
                citations=[],
                retrieval_summary=RetrievalSummary(
                    query_type=plan.query_type,
                    retrieval_methods=list(plan.retrieval_methods),
                    retrieved_evidence_count=0,
                    cited_evidence_count=0,
                ),
            )
            no_handoff = {
                "triggered": False,
                "reason": None,
                "notification_status": "not_required",
                "reference_id": None,
                "priority": None,
            }
            complete_query_log(
                query_id=query_id,
                session_id=session_id,
                user_id=user_id,
                response=no_evidence_response,
                orchestration=orchestration,
                human_handoff=no_handoff,
                conversation_context_used=conversation_context_used,
            )
            update_current_observation(
                output={
                    "answer_status": "no_evidence",
                    "answer": no_evidence_message,
                    "follow_up_context_used": intent.is_follow_up,
                }
            )
            logger.info(
                "No-evidence response returned without evaluation or handoff "
                "query_id=%s session_id=%s retrieval_methods=%s.",
                query_id,
                session_id,
                ",".join(plan.retrieval_methods),
            )
            return no_evidence_response

        # Judge only after existing answer repair and citation validation finish.
        evaluation = evaluate_final_answer(
            effective_query,
            generated.answer,
            evidence,
        )
        handoff = evaluate_score(
            faithfulness=evaluation.faithfulness,
            relevance=evaluation.relevance,
            confidence=evaluation.confidence,
            no_chunks=not evidence,
            faithfulness_status=evaluation.faithfulness_status,
            relevance_status=evaluation.relevance_status,
            confidence_status=evaluation.confidence_status,
            context_precision_status=evaluation.context_precision_status,
            context_precision=evaluation.context_precision,
        )
        evaluation = evaluation.model_copy(
            update={
                "handoff_triggered": handoff["trigger"],
                "handoff_reason": handoff["reason"] if handoff["trigger"] else None,
            }
        )
        handoff_priority = (
            _handoff_priority(handoff["reason"])
            if handoff["trigger"]
            else None
        )
        handoff_reference_id = (
            generate_handoff_reference_id() if handoff["trigger"] else None
        )
        human_handoff = {
            "triggered": handoff["trigger"],
            "reason": handoff["reason"] if handoff["trigger"] else None,
            "notification_status": (
                "pending" if handoff["trigger"] else "not_required"
            ),
            "reference_id": handoff_reference_id,
            "priority": handoff_priority,
        }
        if handoff["trigger"]:
            logger.warning(
                "Human handoff triggered query_id=%s reason=%s faithfulness=%s "
                "relevance=%s judge_confidence=%s.",
                query_id,
                handoff["reason"],
                evaluation.faithfulness,
                evaluation.relevance,
                evaluation.confidence,
            )
            notification_sent = send_handoff_email(
                {
                    "reference_id": handoff_reference_id,
                    "query_id": str(query_id),
                    "langfuse_trace_id": evaluation.langfuse_trace_id,
                    "request_id": request_id_context.get(),
                    "timestamp_india": datetime.now(
                        india_standard_timezone
                    ).strftime("%d %b %Y, %I:%M:%S %p IST"),
                    "priority": handoff_priority,
                    "trigger_reason": handoff["reason"],
                    "user_metadata": {
                        "user_id": user_id,
                        "email": user_email,
                    },
                    "session_id": str(session_id),
                    "query": request.query,
                    "generated_answer": generated.answer,
                    "evaluation_scores": {
                        "faithfulness": evaluation.faithfulness,
                        "relevance": evaluation.relevance,
                        "confidence": evaluation.confidence,
                        "confidence_calibration_status": (
                            evaluation.confidence_calibration_status
                        ),
                    },
                    "evaluation_statuses": {
                        "faithfulness": evaluation.faithfulness_status,
                        "relevance": evaluation.relevance_status,
                        "confidence": evaluation.confidence_status,
                    },
                    "evaluation_rationales": {
                        "faithfulness": evaluation.faithfulness_rationale,
                        "relevance": evaluation.relevance_rationale,
                        "context_precision": evaluation.context_precision_rationale,
                        "confidence": evaluation.confidence_rationale,
                    },
                    "retrieved_chunks": "\n\n".join(
                        item.text[:2000] for item in evidence[:10]
                    ),
                    "retrieved_chunk_count": len(evidence),
                    "included_chunk_count": min(len(evidence), 10),
                    "retrieval_methods": plan.retrieval_methods,
                }
            )
            human_handoff["notification_status"] = (
                "sent" if notification_sent else "failed"
            )
            evaluation = evaluation.model_copy(
                update={
                    "handoff_notification_status": (
                        "sent" if notification_sent else "failed"
                    )
                }
            )
        update_current_observation(
            output={
                "final_evaluation": evaluation.model_dump(mode="json"),
                "human_handoff": human_handoff,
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
            answer=(None if handoff["trigger"] else generated.answer),
            answer_status=(
                "ready"
                if not handoff["trigger"]
                else "pending_human_review"
                if evaluation.handoff_notification_status == "sent"
                else "handoff_notification_failed"
            ),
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
            evaluation=evaluation,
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
                    human_handoff=human_handoff,
                    conversation_context_used=conversation_context_used,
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
                        output={"status": "failed_history_incomplete"},
                    )
                # Do not report a completed answer when its durable history,
                # evidence, and evaluation record could not be committed.
                raise persistence_error
            else:
                if span is not None:
                    span.update(output={"status": "completed"})
        logger.info(
            "RAG request completed query_id=%s session_id=%s "
            "retrieved_evidence_count=%d cited_evidence_count=%d "
            "source_reference_count=%d evidence_sufficient=%s "
            "llm_provider=%s llm_model=%s elapsed_ms=%.1f.",
            query_id,
            session_id,
            len(evidence),
            len(citations),
            source_reference_count,
            generated.evidence_sufficient,
            primary_llm_provider,
            llm_deployment,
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
