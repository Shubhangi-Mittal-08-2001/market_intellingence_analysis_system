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
from app.service.retrieval.errors import RetrievalMethodError
from app.service.retrieval.keyword_retriever import create_keyword_retriever
from app.service.retrieval.market_sql_retriever import retrieve_market_data
from app.service.retrieval.query_engines import (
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


def retrieve(
    query: str,
    user_id: str,
    top_k: int,
) -> tuple[RetrievalPlan, list[RetrievedEvidence]]:
    """Run the selected LlamaIndex retrievers and return their RRF fusion."""
    planning_started_at = perf_counter()
    with observation(
        "retrieval.plan",
        as_type="chain",
        input={"query": query},
    ) as plan_span:
        plan = build_retrieval_plan(query)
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
    logger.info(
        "Query planned type=%s methods=%s sql=%s semantic=%s keyword=%s "
        "structured_target=%s exact_match=%s.",
        plan.query_type,
        ",".join(plan.retrieval_methods),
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
        ",".join(plan.retrieval_methods),
        top_k,
        len(plan.retrieval_methods) > 1,
    )
    try:
        llm = get_llama_index_llm()
        if plan.retrieval_methods == ["semantic"]:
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
                )
                response = query_engine.query(plan.normalized_query)
                evidence = nodes_to_evidence(
                    response.source_nodes,
                    retrieval_methods_by_hash={},
                    preserved_evidence_by_node_id={},
                    default_methods=["semantic"],
                )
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
                "retrieval_methods": plan.retrieval_methods,
                "structured_query": (
                    plan.structured_query.model_dump(mode="json")
                    if plan.structured_query is not None
                    else None
                ),
            },
            metadata={"top_k": top_k},
        ) as prepare_span:
            retrievers = _build_retrievers(plan, user_id, top_k)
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
            top_k,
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
            if retrieval_span is not None:
                retrieval_span.update(
                    output={
                        "result_count": len(evidence),
                        "evidence": evidence_trace_details(evidence),
                    }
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
) -> list[tuple[RetrievalMethod, BaseRetriever]]:
    retrievers: list[tuple[RetrievalMethod, BaseRetriever]] = []
    if plan.semantic_search_required:
        index = create_vector_index()
        retrievers.append(
            (
                "semantic",
                create_user_vector_retriever(index, user_id, top_k),
            )
        )
    if plan.keyword_search_required:
        retrievers.append(
            (
                "bm25",
                create_keyword_retriever(
                    user_id,
                    top_k,
                    exact_match=plan.exact_match,
                ),
            )
        )
    structured_query = plan.structured_query
    if structured_query is not None:
        if structured_query.target == "market_data":
            operation = lambda query: retrieve_market_data(query, top_k)
        else:
            operation = lambda _: retrieve_structured(
                user_id,
                structured_query,
                top_k,
            )
        retrievers.append(
            (
                "sql",
                EvidenceRetriever(operation),
            )
        )
    return retrievers
