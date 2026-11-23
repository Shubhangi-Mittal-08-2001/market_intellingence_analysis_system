"""Central LangGraph orchestrator for RAG and specialist collaboration."""

import logging
import re
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.observability.tracing import observation
from app.schema.agent_orchestration import (
    OrchestrationResult,
    OrchestratorState,
    SpecialistTask,
)
from app.schema.retrieval import (
    RetrievalPlan,
    RetrievedEvidence,
    evidence_registry_key,
)
from app.service.agents.react_supervisor import run_react_supervisor
from app.service.mcp.tavily_client import requested_research_dimensions
from app.service.retrieval.answer_service import generate_answer
from app.service.retrieval.retrieval_planner import build_retrieval_plan
from app.service.orchestration.graph_diagram import save_langgraph_png
from app.service.query_budget import current_query_budget

logger = logging.getLogger(__name__)

_COMPETITOR_CUES = re.compile(
    r"\b(?:competitors?|rivals?|competitive|competitor products?|"
    r"feature comparison|market positioning|competitive landscape|"
    r"product roadmaps?|go[- ]to[- ]market|gtm|customer segments?|"
    r"competitive advantages?|strengths and weaknesses|"
    r"announcements?|product launches?|feature updates?|"
    r"funding|acquisitions?|partnerships?)\b"
)
_PRICING_CUES = re.compile(
    r"\b(?:pricing|prices?|price changes?|monthly price|pricing models?|"
    r"pricing tiers?|pricing strateg(?:y|ies)|pricing changes?|"
    r"competitive pricing|price comparison|price point)\b",
    re.I,
)
_NON_PRICING_COMPETITOR_CUES = re.compile(
    r"\b(?:feature comparison|positioning|product roadmaps?|go[- ]to[- ]market|"
    r"gtm|customer segments?|competitive advantages?|strengths and weaknesses|"
    r"announcements?|product launches?|feature updates?|funding|acquisitions?|"
    r"partnerships?|market share|product capabilities?)\b",
    re.I,
)
_TRENDS_CUES = re.compile(
    r"\b(?:market trends?|industry trends?|emerging|forecast|outlook|"
    r"market growth|industry growth|market shifts?|adoption trends?|"
    r"future of the market|regulatory trends?|market size|cagr|"
    r"growth rate|growth drivers?|future growth|growth potential|"
    r"growth prospects?|technology trends?|technological disruption|"
    r"industry disruption|disruptions?|competitive threats?|"
    r"competitive landscape|competitive pressure|regulatory risks?|"
    r"regulatory developments?|growth opportunit(?:y|ies)|"
    r"industry opportunities|policy shifts?)\b"
)
_ANALYTICAL_CUES = re.compile(
    r"\b(?:compare|comparison|contrast|assess|evaluate|analy[sz]e|"
    r"recommend(?:ations?)?|strateg(?:y|ies|ic)|swot|threats?|"
    r"implications?|position(?:ing)?|strengths?|weakness(?:es)?|risks?|"
    r"opportunit(?:y|ies)|why|explain|impact|growth|trends?|forecast|"
    r"outlook|drivers?|differentiate|go[- ]to[- ]market|gtm)\b",
    re.I,
)
_CURRENT_RESEARCH_CUES = re.compile(
    r"\b(?:recent(?:ly)?|latest|current(?:ly)?|today|this quarter|"
    r"last quarter|newly announced|announcements?|product launches?|"
    r"feature updates?|pricing changes?|acquisitions?|partnership "
    r"announcements?|regulatory developments?|policy changes?)\b",
    re.I,
)
_DEFINITION_QUERY_CUES = re.compile(
    r"^(?:what is|define|definition of|meaning of)\s+"
    r"(?:the\s+)?[\w][\w\s-]{1,100}\??$",
    re.I,
)
def _build_routing_decision(
    query: str,
    plan: RetrievalPlan,
) -> dict[str, Any]:
    """Build deterministic specialist and external-research fallbacks for ReAct."""
    normalized_query = " ".join(query.casefold().split())
    wants_pricing = bool(_PRICING_CUES.search(normalized_query))
    direct_structured_lookup = (
        plan.query_type == "structured"
        and plan.retrieval_methods == ["sql"]
        and not _ANALYTICAL_CUES.search(normalized_query)
        and not _CURRENT_RESEARCH_CUES.search(normalized_query)
        and not wants_pricing
    )
    if direct_structured_lookup:
        logger.info(
            "No specialist fallback selected for direct structured-data lookup."
        )
        return {"specialist_tasks": []}

    if _CURRENT_RESEARCH_CUES.search(normalized_query) and not wants_pricing:
        logger.info(
            "Marked explicit current or recent query for external-search fallback."
        )
        return {
            "specialist_tasks": [],
            "external_research_requested": True,
        }

    if (
        _DEFINITION_QUERY_CUES.fullmatch(normalized_query)
        or (
            plan.query_type == "keyword"
            and not _ANALYTICAL_CUES.search(normalized_query)
        )
    ) and not wants_pricing:
        logger.info(
            "No specialist fallback selected for direct definition or keyword lookup."
        )
        return {"specialist_tasks": []}

    wants_competitor = bool(_COMPETITOR_CUES.search(normalized_query))
    wants_trends = bool(_TRENDS_CUES.search(normalized_query))
    if wants_pricing and not _NON_PRICING_COMPETITOR_CUES.search(normalized_query):
        wants_competitor = False
    tasks: list[SpecialistTask] = []
    if wants_pricing:
        tasks.append(
            SpecialistTask(
                agent="pricing_analysis",
                objective=(
                    "Analyze source-backed product prices, tiers, pricing models, "
                    "target customer segments, pricing strategies, and stated "
                    "update dates. Compare only like-for-like values and make "
                    "recommendations conditional on the supplied evidence."
                ),
            )
        )
    if wants_competitor:
        tasks.append(
            SpecialistTask(
                agent="competitor_intelligence",
                objective=(
                    "Analyze the competitor-specific evidence relevant to the "
                    "user query, including products, features, funding, "
                    "customer segments, roadmaps, and GTM only when present. "
                    "Support any recommendation with cited source evidence."
                ),
            )
        )
    if wants_trends:
        tasks.append(
            SpecialistTask(
                agent="market_trends",
                objective=(
                    "Analyze relevant market size, CAGR, industry shifts, "
                    "adoption, regulation, and trend evidence. Distinguish "
                    "descriptive trends from evidenced causal growth drivers."
                ),
            )
        )

    if wants_competitor and wants_trends and not wants_pricing:
        combined_task = SpecialistTask(
            agent="competitor_intelligence",
            objective=(
                "Provide one integrated analysis of the requested competitor "
                "and market-trend dimensions. Cover company/product positioning "
                "and relevant market size, growth, industry shifts, adoption, "
                "and regulation only where the supplied evidence supports them. "
                "Preserve segment definitions and periods, distinguish "
                "descriptive trends from causal growth drivers, and support "
                "cross-impact conclusions with source evidence."
            ),
        )
        specialist_tasks = [combined_task.model_dump()]
    elif tasks:
        specialist_tasks = [task.model_dump() for task in tasks]
    else:
        specialist_tasks = []
    logger.info(
        "Prepared deterministic specialist fallback agents=%s.",
        [task["agent"] for task in specialist_tasks],
    )
    return {"specialist_tasks": specialist_tasks}


def _synthesize(state: OrchestratorState) -> dict[str, Any]:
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


def _build_orchestrator_graph():
    """Build the plan → ReAct tools → synthesis graph used for each in-scope query."""
    graph = StateGraph(OrchestratorState)

    def plan_query(state: OrchestratorState) -> dict[str, Any]:
        """Classify retrieval intent and prepare the supervisor's initial plan."""
        with observation(
            "orchestration.plan",
            as_type="chain",
            input={"query_id": state.get("query_id"), "query": state["query"]},
        ) as span:
            plan = build_retrieval_plan(state["query"])
            if span is not None:
                span.update(output=plan.model_dump(mode="json"))
        logger.info(
            "Retrieval plan created query_id=%s query_type=%s methods=%s.",
            state.get("query_id"),
            plan.query_type,
            ",".join(plan.retrieval_methods),
        )
        return {"plan": plan}

    def react_supervisor(state: OrchestratorState) -> dict[str, Any]:
        """Run ReAct with deterministic specialist and external-search fallbacks."""
        fallback = _build_routing_decision(state["query"], state["plan"])
        result = run_react_supervisor(
            query=state["query"],
            plan=state["plan"],
            user_id=state["user_id"],
            top_k=state["top_k"],
            document_ids=state.get("document_ids", []),
            request_deadline=state.get("request_deadline"),
            fallback_tasks=fallback["specialist_tasks"],
            fallback_external_research=bool(
                fallback.get("external_research_requested")
                or _CURRENT_RESEARCH_CUES.search(state["query"])
            ),
        )
        with observation(
            "orchestration.react_supervisor",
            as_type="chain",
            input={"query": state["query"], "plan": state["plan"].model_dump(mode="json")},
        ) as span:
            if span is not None:
                span.update(
                    output={
                        "selected_tools": result["supervisor_selected_tools"],
                        "specialist_tasks": result["specialist_tasks"],
                        "external_research_status": result["external_research_status"],
                        "evidence_count": len(result["evidence"]),
                    }
                )
        return result

    graph.add_node("plan_query", plan_query)
    graph.add_node("react_supervisor", react_supervisor)
    graph.add_node("synthesize", _synthesize)
    graph.add_edge(START, "plan_query")
    graph.add_edge("plan_query", "react_supervisor")
    graph.add_edge("react_supervisor", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()

_ORCHESTRATOR_GRAPH = _build_orchestrator_graph()
save_langgraph_png(_ORCHESTRATOR_GRAPH, "query_orchestrator")


def run_orchestration(
    query: str,
    user_id: str,
    top_k: int,
    document_ids: list[str] | None = None,
    query_id: str | None = None,
) -> OrchestrationResult:
    """Run RAG retrieval, selective agent collaboration, and answer synthesis."""
    logger.info("Starting query orchestration top_k=%d.", top_k)
    budget = current_query_budget()
    state = _ORCHESTRATOR_GRAPH.invoke(
        {
            "query_id": query_id,
            "query": query,
            "user_id": user_id,
            "top_k": top_k,
            "document_ids": document_ids or [],
            "request_deadline": budget.deadline if budget is not None else None,
            "agent_findings": [],
            "specialist_evidence": [],
        }
    )
    logger.info(
        "Query orchestration completed agent_count=%d.",
        len(state.get("agent_findings", [])),
    )
    return OrchestrationResult(
        plan=state["plan"],
        evidence=state["evidence"],
        generated_answer=state["generated_answer"],
        delegation_reason=state["delegation_reason"],
        specialist_tasks=state.get("specialist_tasks", []),
        supervisor_selected_tools=state.get("supervisor_selected_tools", []),
        agent_findings=state.get("agent_findings", []),
        specialist_evidence=state.get("specialist_evidence", []),
    )
