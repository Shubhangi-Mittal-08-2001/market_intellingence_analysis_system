"""Route retrieval methods into LlamaIndex query engines and fusion."""

import logging
from time import perf_counter

from llama_index.core.base.base_retriever import BaseRetriever

from app.config.llm import get_llama_index_llm
from app.schema.retrieval import (
    RetrievalMethod,
    RetrievalPlan,
    RetrievedEvidence,
)
from app.observability.tracing import observation
from app.service.document_management.repository import (
    has_searchable_user_documents,
)
from app.service.retrieval.errors import RetrievalMethodError
from app.service.retrieval.keyword_retriever import create_keyword_retriever
from app.service.retrieval.market_sql_retriever import retrieve_market_data
from app.service.retrieval.llamaindex_retrieval import (
    EvidenceRetriever,
    create_retriever_query_engine,
    evidence_trace_details,
    method_map,
    nodes_to_evidence,
)
from app.service.retrieval.retrieval_planner import build_retrieval_plan
from app.service.retrieval.sql_retriever import retrieve_structured
from app.service.retrieval.vector_retriever import (
    create_user_vector_retriever,
    create_vector_index,
    create_vector_query_engine,
)

logger = logging.getLogger(__name__)


def _enforce_document_scope(
    evidence: list[RetrievedEvidence],
    document_ids: list[str] | None,
) -> list[RetrievedEvidence]:
    """Enforce selection for document evidence and retain shared market SQL."""
    selected_ids = set(document_ids or [])
    if not selected_ids:
        return evidence

    scoped_evidence = [
        item
        for item in evidence
        if str(
            item.document_id
            or item.metadata.get("document_id")
            or item.metadata.get("ref_doc_id")
            or ""
        )
        in selected_ids
        or (item.is_shared_market_data and "sql" in item.retrieval_methods)
        or (
            item.retrieval_methods == ["sql"]
            and item.metadata.get("operation") == "count"
            and item.document_scope_ids is not None
            and set(item.document_scope_ids) == selected_ids
        )
    ]
    excluded_count = len(evidence) - len(scoped_evidence)
    if excluded_count:
        logger.error(
            "Retrieval backend returned out-of-scope evidence; excluded_count=%d "
            "selected_document_count=%d.",
            excluded_count,
            len(selected_ids),
        )
    return scoped_evidence


def retrieve(
    query: str,
    user_id: str,
    top_k: int,
    *,
    excluded_methods: set[RetrievalMethod] | None = None,
    selected_methods: list[RetrievalMethod] | None = None,
    document_ids: list[str] | None = None,
) -> tuple[RetrievalPlan, list[RetrievedEvidence]]:
    """Trace and run retrieval planning, source searches, and result fusion."""
    with observation(
        "retrieval.pipeline",
        as_type="chain",
        input={"query": query},
        metadata={
            "top_k": top_k,
            "excluded_methods": sorted(excluded_methods or set()),
            "document_ids": document_ids or [],
        },
    ) as pipeline_span:
        plan, evidence = _retrieve(
            query,
            user_id,
            top_k,
            excluded_methods=excluded_methods,
            selected_methods=selected_methods,
            document_ids=document_ids,
        )
        if pipeline_span is not None:
            pipeline_span.update(
                output={
                    "normalized_query": plan.normalized_query,
                    "query_type": plan.query_type,
                    "planned_methods": plan.retrieval_methods,
                    "structured_target": (
                        plan.structured_query.target
                        if plan.structured_query is not None
                        else None
                    ),
                    "evidence_count": len(evidence),
                    "retrieval_methods": list(
                        dict.fromkeys(
                            method
                            for item in evidence
                            for method in item.retrieval_methods
                        )
                    ),
                }
            )
        return plan, evidence


def _retrieve(
    query: str,
    user_id: str,
    top_k: int,
    *,
    excluded_methods: set[RetrievalMethod] | None = None,
    selected_methods: list[RetrievalMethod] | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
) -> tuple[RetrievalPlan, list[RetrievedEvidence]]:
    """Run the selected LlamaIndex retrievers and return their RRF fusion."""
    planning_started_at = perf_counter()
    with observation(
        "retrieval.plan",
        as_type="chain",
        input={"query": query},
    ) as plan_span:
        plan = build_retrieval_plan(query, selected_methods=selected_methods)
        if plan_span is not None:
            plan_span.update(
                output={
                    "normalized_query": plan.normalized_query,
                    "query_type": plan.query_type,
                    "retrieval_methods": plan.retrieval_methods,
                    "reason": plan.reason,
                    "execution_plan": plan.execution_plan,
                    "structured_target": (
                        plan.structured_query.target
                        if plan.structured_query is not None
                        else None
                    ),
                    "structured_query": (
                        plan.structured_query.model_dump(mode="json")
                        if plan.structured_query is not None
                        else None
                    ),
                    "exact_match": plan.exact_match,
                }
            )
    excluded_methods = excluded_methods or set()
    selected_methods = [
        method
        for method in plan.retrieval_methods
        if method not in excluded_methods
    ]
    if (
        any(method in {"semantic", "bm25"} for method in selected_methods)
        and not has_searchable_user_documents(
            user_id,
            document_ids=document_ids,
            document_id=document_id,
        )
    ):
        skipped_document_methods = [
            method for method in selected_methods if method in {"semantic", "bm25"}
        ]
        selected_methods = [
            method for method in selected_methods if method not in {"semantic", "bm25"}
        ]
        logger.info(
            "Skipped user-document retrieval because no active processed "
            "documents with embedded chunks exist user_id=%s "
            "skipped_methods=%s.",
            user_id,
            ",".join(skipped_document_methods),
        )
    if not selected_methods:
        logger.info(
            "Retrieval skipped because no runnable methods remain "
            "excluded_methods=%s.",
            ",".join(sorted(excluded_methods)),
        )
        return plan, []
    logger.info(
        "Query planned type=%s methods=%s sql=%s semantic=%s keyword=%s "
        "structured_target=%s exact_match=%s.",
        plan.query_type,
        ",".join(selected_methods),
        plan.sql_required,
        plan.semantic_search_required,
        plan.keyword_search_required,
        (
            plan.structured_query.target
            if plan.structured_query is not None
            else "none"
        ),
        plan.exact_match,
    )
    logger.debug(
        "Query processing completed elapsed_ms=%.1f.",
        (perf_counter() - planning_started_at) * 1000,
    )
    started_at = perf_counter()
    logger.info(
        "Retrieval execution started methods=%s top_k=%d rrf=%s.",
        ",".join(selected_methods),
        top_k,
        len(selected_methods) > 1,
    )
    try:
        llm = get_llama_index_llm()
        if selected_methods == ["semantic"]:
            with observation(
                "retrieval.semantic",
                as_type="retriever",
                input={"query": plan.normalized_query},
                metadata={"top_k": top_k},
            ) as semantic_span:
                index = create_vector_index()
                query_engine = create_vector_query_engine(
                    index,
                    user_id,
                    top_k,
                    llm,
                    document_id=document_id,
                    document_ids=document_ids,
                )
                response = query_engine.query(plan.normalized_query)
                evidence = nodes_to_evidence(
                    response.source_nodes,
                    retrieval_methods_by_hash={},
                    preserved_evidence_by_node_id={},
                    default_methods=["semantic"],
                )
                evidence = _enforce_document_scope(evidence, document_ids)
                if semantic_span is not None:
                    semantic_span.update(
                        output={
                            "evidence_count": len(evidence),
                            "evidence": evidence_trace_details(evidence),
                        }
                    )
            logger.info(
                "Vector query engine completed result_count=%d elapsed_ms=%.1f.",
                len(evidence),
                (perf_counter() - started_at) * 1000,
            )
            return plan, evidence

        with observation(
            "retrieval.prepare",
            as_type="chain",
            input={
                "query": plan.normalized_query,
                "retrieval_methods": selected_methods,
                "structured_query": (
                    plan.structured_query.model_dump(mode="json")
                    if plan.structured_query is not None
                    else None
                ),
            },
            metadata={"top_k": top_k},
        ) as prepare_span:
            retrievers = _build_retrievers(
                plan,
                user_id,
                top_k,
                excluded_methods=excluded_methods,
                document_id=document_id,
                document_ids=document_ids,
            )
            if prepare_span is not None:
                prepare_span.update(
                    output={"retriever_count": len(retrievers)}
                )
        if not retrievers:
            logger.info(
                "No retrieval results available method_count=%d.",
                len(plan.retrieval_methods),
            )
            return plan, []

        query_engine, tracked_retrievers = create_retriever_query_engine(
            retrievers,
            llm,
            top_k=top_k,
        )
        fusion_enabled = len(retrievers) > 1
        with observation(
            "retrieval.fusion.rrf" if fusion_enabled else "retrieval.query_engine",
            as_type="retriever",
            input={
                "query": plan.normalized_query,
                "retrieval_methods": [method for method, _ in retrievers],
            },
            metadata={
                "top_k": top_k,
                "fusion": "reciprocal_rank_fusion" if fusion_enabled else None,
            },
        ) as retrieval_span:
            response = query_engine.query(plan.normalized_query)
            preserved_evidence = {
                node_id: item
                for _, retriever in retrievers
                if isinstance(retriever, EvidenceRetriever)
                for node_id, item in retriever.evidence_by_node_id.items()
            }
            evidence = nodes_to_evidence(
                response.source_nodes,
                retrieval_methods_by_hash=method_map(tracked_retrievers),
                preserved_evidence_by_node_id=preserved_evidence,
                default_methods=[method for method, _ in retrievers],
            )
            evidence = _enforce_document_scope(evidence, document_ids)
            if retrieval_span is not None:
                retrieval_span.update(
                    output={
                        "result_count": len(evidence),
                        "evidence": evidence_trace_details(evidence),
                    }
                )
        failed_methods = [
            f"{retriever.method}:{retriever.last_error}"
            for retriever in tracked_retrievers
            if retriever.last_error
        ]
        if failed_methods:
            logger.warning(
                "Retrieval completed with failed methods=%s successful_methods=%s "
                "result_count=%d.",
                ",".join(failed_methods),
                ",".join(
                    retriever.method
                    for retriever in tracked_retrievers
                    if not retriever.last_error
                ),
                len(evidence),
            )
            if len(failed_methods) == len(tracked_retrievers):
                raise RetrievalMethodError(
                    "+".join(retriever.method for retriever in tracked_retrievers)
                )
        if len(retrievers) > 1:
            logger.info(
                "QueryFusionRetriever RRF completed method_counts=%s "
                "fused_count=%d.",
                ",".join(
                    f"{retriever.method}:{len(retriever.node_hashes)}"
                    for retriever in tracked_retrievers
                ),
                len(evidence),
            )
        logger.info(
            "LlamaIndex retrieval completed methods=%s result_count=%d "
            "elapsed_ms=%.1f.",
            ",".join(method for method, _ in retrievers),
            len(evidence),
            (perf_counter() - started_at) * 1000,
        )
        return plan, evidence
    except RetrievalMethodError:
        raise
    except Exception as error:
        method_label = "+".join(plan.retrieval_methods)
        logger.error(
            "LlamaIndex retrieval failed methods=%s error_type=%s.",
            method_label,
            type(error).__name__,
        )
        raise RetrievalMethodError(method_label) from error


def _build_retrievers(
    plan: RetrievalPlan,
    user_id: str,
    top_k: int,
    *,
    excluded_methods: set[RetrievalMethod] | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
) -> list[tuple[RetrievalMethod, BaseRetriever]]:
    excluded_methods = excluded_methods or set()
    retrievers: list[tuple[RetrievalMethod, BaseRetriever]] = []
    if plan.semantic_search_required and "semantic" not in excluded_methods:
        index = create_vector_index()
        retrievers.append(
            (
                "semantic",
                create_user_vector_retriever(
                    index, user_id, top_k, document_id=document_id,
                    document_ids=document_ids,
                ),
            )
        )
    if plan.keyword_search_required and "bm25" not in excluded_methods:
        retrievers.append(
            (
                "bm25",
                create_keyword_retriever(
                    user_id,
                    top_k,
                    exact_match=plan.exact_match,
                    document_id=document_id,
                    document_ids=document_ids,
                ),
            )
        )
    structured_query = plan.structured_query
    if structured_query is not None and "sql" not in excluded_methods:
        if structured_query.target == "market_data":
            operation = lambda query: retrieve_market_data(query, top_k)
        else:
            operation = lambda _: retrieve_structured(
                user_id,
                structured_query,
                top_k,
                document_ids=document_ids,
            )
        retrievers.append(
            (
                "sql",
                EvidenceRetriever(operation, top_k),
            )
        )
    return retrievers
