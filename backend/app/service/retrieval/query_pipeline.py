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
from app.service.retrieval.answer_service import generate_answer
from app.service.retrieval.retrieval_planner import build_retrieval_plan
from app.service.retrieval.query_progress import report_progress
from app.service.retrieval.query_processor import is_explicit_market_data_request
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
        external_status = state.get("external_research_status", "unavailable")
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
                "but returned no source evidence. State this source-coverage "
                "limitation without treating it as proof that no external "
                "information exists."
            )
    if is_explicit_market_data_request(state["plan"].normalized_query):
        market_row = next((item for item in evidence if item.is_shared_market_data), None)
        if market_row is not None:
            evidence = [market_row, *(item for item in evidence if item is not market_row)]
        query += (
            "\n\nFor requested market-table facts, cite supporting market SQL rows. "
            "If those rows do not support a requested fact, say that the SQL evidence "
            "is unavailable. Attribute any report-only facts to the report."
        )
    evidence, omitted_evidence_count = _limit_answer_evidence(
        evidence,
        top_k=state["top_k"],
        preferred_evidence=external_evidence,
    )
    if omitted_evidence_count:
        query += (
            "\n\nSystem retrieval budget: the answer context is limited to "
            f"all Tavily results plus up to {state['top_k']} total evidence "
            f"items when possible; {omitted_evidence_count} lower-ranked "
            "internal items were omitted. Do not imply that the answer covers "
            "evidence that is not included. State any resulting coverage "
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
            session_summary=state.get("session_summary", ""),
        )
    }


def _limit_answer_evidence(
    evidence: list[RetrievedEvidence],
    *,
    top_k: int,
    preferred_evidence: list[RetrievedEvidence],
) -> tuple[list[RetrievedEvidence], int]:
    """Bound answer context while retaining internal grounding for external claims."""
    limit = max(1, top_k, len(preferred_evidence))
    # Give Tavily context first access to the answer budget. The answer
    # evaluator, rather than retrieval prefiltering, judges its relevance.
    external_limit = limit if preferred_evidence else 0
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
    session_summary: str = "",
) -> QueryProcessingResult:
    """Run ReAct directly, then synthesize its selected tools' evidence.

    This path has no always-on LangGraph. ReAct-selected specialist tools invoke
    their own Plan-Act-Check graph from inside the selected tool call.
    """
    report_progress("plan")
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
        session_summary=session_summary,
    )
    synthesis_state = {
        "query_id": query_id,
        "session_summary": session_summary,
        "query": query,
        "top_k": top_k,
        **result,
    }
    report_progress("draft")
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
