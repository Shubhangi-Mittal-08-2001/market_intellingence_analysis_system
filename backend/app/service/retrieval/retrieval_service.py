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
from app.service.retrieval.errors import RetrievalMethodError
from app.service.retrieval.keyword_retriever import create_keyword_retriever
from app.service.retrieval.query_engines import (
    EvidenceRetriever,
    create_retriever_query_engine,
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
    plan = build_retrieval_plan(query)
    logger.info(
        "Query planned type=%s methods=%s sql=%s semantic=%s keyword=%s.",
        plan.query_type,
        ",".join(plan.retrieval_methods),
        plan.sql_required,
        plan.semantic_search_required,
        plan.keyword_search_required,
    )
    logger.info(
        "Query processing completed elapsed_ms=%.1f.",
        (perf_counter() - planning_started_at) * 1000,
    )

    started_at = perf_counter()
    try:
        llm = get_llama_index_llm()
        if plan.retrieval_methods == ["semantic"]:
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
            logger.info(
                "Vector query engine completed result_count=%d elapsed_ms=%.1f.",
                len(evidence),
                (perf_counter() - started_at) * 1000,
            )
            return plan, evidence

        retrievers = _build_retrievers(plan, user_id, top_k)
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
        retrievers.append(
            (
                "sql",
                EvidenceRetriever(
                    lambda _: retrieve_structured(
                        user_id,
                        structured_query,
                        top_k,
                    )
                ),
            )
        )
    return retrievers
