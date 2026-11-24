"""Run ReAct-selected query tools and synthesize their grounded answer."""

import logging
from typing import Any

from app.schema.agent_orchestration import QueryProcessingResult
from app.schema.retrieval import (
    RetrievalPlan,
    RetrievedEvidence,
    evidence_registry_key,
)
from app.service.agents.react_supervisor import run_react_supervisor
from app.service.mcp.tavily_client import requested_research_dimensions
from app.service.retrieval.answer_service import generate_answer
from app.service.retrieval.retrieval_planner import build_retrieval_plan
from app.service.query_budget import current_query_budget

logger = logging.getLogger(__name__)


def _synthesize(state: dict[str, Any]) -> dict[str, Any]:
    """Merge supervisor evidence and findings, then create the grounded answer."""
    query = state["plan"].normalized_query
    evidence = _merge_specialist_evidence(
        state["evidence"], state.get("specialist_evidence", [])
    )
    external_evidence = [
        item for item in evidence
        if item.metadata.get("evidence_origin") == "MCP"
    ]
    if state.get("external_research_requested"):
        external_query = state.get("external_research_query") or query
        external_status = state.get("external_research_status", "unavailable")
        requested_external_dimensions = requested_research_dimensions(
            external_query
        )
        covered_external_dimensions = {
            dimension
            for item in external_evidence
            for dimension in item.metadata.get(
                "research_dimensions",
                [item.metadata.get("research_dimension")],
            )
            if isinstance(dimension, str)
        }
        missing_external_dimensions = [
            dimension
            for dimension in requested_external_dimensions
            if dimension not in covered_external_dimensions
        ]
        if external_status == "unavailable":
            query += (
                "\n\nSystem evidence status (not user-provided): external "
                "research was unavailable. Use supplied internal evidence only, "
                "state that current external research could not be completed, "
                "and do not describe this status as user-provided."
            )
        elif external_status == "identity_unverified":
            query += (
                "\n\nSystem evidence status: external research could not verify "
                "the identity of the named organization. Use accepted sources "
                "only for industry-level context and state that "
                "competitor-specific external verification is unavailable."
            )
        elif not external_evidence:
            query += (
                "\n\nSystem evidence status: external research completed "
                "but returned no accepted sources. State this source-coverage "
                "limitation without treating it as proof that no external "
                "information exists."
            )
        if missing_external_dimensions:
            query += (
                "\n\nSystem evidence coverage gap: external research "
                "returned no accepted source for "
                + ", ".join(missing_external_dimensions)
                + ". State that gap explicitly; do not treat internal or "
                "synthetic report statements as current external verification."
            )
    evidence, omitted_evidence_count = _limit_answer_evidence(
        evidence,
        top_k=state["top_k"],
        preferred_evidence=external_evidence,
    )
    if omitted_evidence_count:
        query += (
            "\n\nSystem retrieval budget: the answer context is limited to "
            f"{state['top_k']} evidence items; {omitted_evidence_count} lower-"
            "ranked retrieved items were omitted. Do not imply that the answer "
            "covers evidence that is not included. State any resulting coverage "
            "limitations explicitly."
        )
        logger.info(
            "Applied final answer evidence budget top_k=%d retained_count=%d "
            "omitted_count=%d.",
            state["top_k"],
            len(evidence),
            omitted_evidence_count,
        )
    agent_findings = _bind_agent_evidence_ids(
        state.get("agent_findings", []), evidence
    )
    return {
        "evidence": evidence,
        "generated_answer": generate_answer(
            query,
            evidence,
            agent_findings=agent_findings,
            query_id=state.get("query_id"),
        )
    }


def _limit_answer_evidence(
    evidence: list[RetrievedEvidence],
    *,
    top_k: int,
    preferred_evidence: list[RetrievedEvidence],
) -> tuple[list[RetrievedEvidence], int]:
    """Bound answer context while retaining internal grounding for external claims."""
    limit = max(1, top_k)
    external_limit = limit // 3 if limit >= 3 else 0
    preferred_keys = {evidence_registry_key(item) for item in preferred_evidence}
    preferred = [
        item for item in evidence if evidence_registry_key(item) in preferred_keys
    ][:external_limit]
    preferred_set = {evidence_registry_key(item) for item in preferred}
    remaining = limit - len(preferred)
    other = [
        item for item in evidence if evidence_registry_key(item) not in preferred_set
    ]
    selected = [*other[:remaining], *preferred]
    selected_keys = {evidence_registry_key(item) for item in selected}
    omitted = sum(
        1 for item in evidence if evidence_registry_key(item) not in selected_keys
    )
    return selected, omitted


def _bind_agent_evidence_ids(
    findings: list[dict[str, Any]],
    evidence: list[RetrievedEvidence],
) -> list[dict[str, Any]]:
    """Resolve specialist-local evidence keys into final merged S identifiers."""
    source_ids_by_key = {
        evidence_registry_key(item): f"S{index}"
        for index, item in enumerate(evidence, start=1)
    }
    bound_findings = []
    for finding in findings:
        bound = dict(finding)
        bound["source_ids"] = list(
            dict.fromkeys(
                source_ids_by_key[key]
                for key in finding.get("cited_evidence_keys", [])
                if key in source_ids_by_key
            )
        )
        bound_findings.append(bound)
    return bound_findings


def _merge_specialist_evidence(
    evidence: list[RetrievedEvidence],
    additional: list[dict[str, Any]],
) -> list[RetrievedEvidence]:
    """Include traceable evidence from specialist refinement in synthesis."""
    merged = list(evidence)
    seen = {evidence_registry_key(item) for item in evidence}
    for item in additional:
        restored = RetrievedEvidence(
            text=item["text"],
            source=item["source_name"],
            metadata=item.get("metadata", {}),
            document_id=item.get("document_id"),
            node_id=item.get("node_id"),
            source_references=item.get("source_references", []),
            retrieval_methods=item.get("retrieval_methods", []),
            rrf_score=item.get("rrf_score", 0.0),
        )
        identity = evidence_registry_key(restored)
        if identity not in seen:
            merged.append(restored)
            seen.add(identity)
    return merged


def process_in_scope_query(
    *,
    query: str,
    user_id: str,
    top_k: int,
    document_ids: list[str] | None = None,
    query_id: str | None = None,
) -> QueryProcessingResult:
    """Run ReAct directly, then synthesize its selected tools' evidence.

    This path has no always-on LangGraph. ReAct-selected specialist tools invoke
    their own Plan-Act-Check graph from inside the selected tool call.
    """
    logger.info("Starting ReAct tool selection top_k=%d.", top_k)
    plan = build_retrieval_plan(
        query,
        selected_methods=["semantic", "bm25", "sql"],
    ).model_copy(
        update={
            "reason": (
                "These retrieval methods are available to ReAct; ReAct selects "
                "which tools to execute for this request."
            ),
            "execution_plan": [
                "Available tool: semantic document search.",
                "Available tool: BM25 document search.",
                "Available tool: structured SQL search.",
            ],
        }
    )
    budget = current_query_budget()
    result = run_react_supervisor(
        query=query,
        plan=plan,
        user_id=user_id,
        top_k=top_k,
        document_ids=document_ids or [],
        request_deadline=budget.deadline if budget is not None else None,
    )
    synthesis_state = {
        "query_id": query_id,
        "query": query,
        "top_k": top_k,
        **result,
    }
    synthesized = _synthesize(synthesis_state)
    logger.info(
        "In-scope query processing completed selected_tools=%s "
        "evidence_count=%d agent_count=%d.",
        ",".join(result["supervisor_selected_tools"]) or "none",
        len(synthesized["evidence"]),
        len(result["agent_findings"]),
    )
    return QueryProcessingResult(
        plan=result["plan"],
        evidence=synthesized["evidence"],
        generated_answer=synthesized["generated_answer"],
        delegation_reason=result["delegation_reason"],
        specialist_tasks=result["specialist_tasks"],
        supervisor_selected_tools=result["supervisor_selected_tools"],
        agent_findings=result["agent_findings"],
        specialist_evidence=result["specialist_evidence"],
    )
