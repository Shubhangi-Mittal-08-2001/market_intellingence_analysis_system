"""Central LangGraph orchestrator for RAG and specialist collaboration."""

import logging
import re
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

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
from app.service.agents.competitor_intelligence_agent import (
    run_competitor_intelligence,
)
from app.service.agents.market_trends_agent import run_market_trends
from app.service.mcp.tavily_client import (
    requested_research_dimensions,
    research_with_tavily,
)
from app.service.retrieval.answer_service import generate_answer
from app.service.retrieval.retrieval_service import retrieve
from app.service.orchestration.graph_diagram import save_langgraph_png
from app.service.query_budget import current_query_budget

logger = logging.getLogger(__name__)

_COMPETITOR_CUES = re.compile(
    r"\b(?:competitors?|rivals?|competitive|competitor products?|"
    r"feature comparison|market positioning|competitive landscape|"
    r"product roadmaps?|go[- ]to[- ]market|gtm|customer segments?|"
    r"competitive advantages?|strengths and weaknesses|"
    r"announcements?|product launches?|feature updates?|pricing|price changes?|"
    r"funding|acquisitions?|partnerships?)\b"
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
_CONTROLLED_CAPABILITY_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "customer_insights",
        re.compile(r"\b(?:customer insights?|customer needs?|buyer behavior)\b"),
    ),
    (
        "pricing_analysis",
        re.compile(r"\b(?:pricing analysis|pricing strategy|price analysis)\b"),
    ),
    (
        "swot_strategic_analysis",
        re.compile(r"\b(?:swot|strategic analysis|strategic implications?)\b"),
    ),
)


def _build_routing_decision(
    query: str,
    plan: RetrievalPlan,
) -> dict[str, Any]:
    """Select specialists and collaboration pattern for the user query."""
    normalized_query = " ".join(query.casefold().split())
    controlled_capabilities = [
        capability
        for capability, cue in _CONTROLLED_CAPABILITY_CUES
        if cue.search(normalized_query)
    ]
    direct_structured_lookup = (
        plan.query_type == "structured"
        and plan.retrieval_methods == ["sql"]
        and not _ANALYTICAL_CUES.search(normalized_query)
        and not _CURRENT_RESEARCH_CUES.search(normalized_query)
    )
    if direct_structured_lookup:
        decision = {
            "specialist_tasks": [],
            "controlled_capabilities": controlled_capabilities,
            "routing_pattern": "controlled",
            "delegation_reason": (
                "The request is a direct structured-data lookup; the retrieved "
                "SQL evidence can be synthesized without specialist LLM calls."
            ),
        }
        logger.info(
            "Query delegation selected pattern=controlled agents=[] "
            "reason=direct_structured_lookup."
        )
        return decision

    if _CURRENT_RESEARCH_CUES.search(normalized_query):
        decision = {
            "specialist_tasks": [],
            "controlled_capabilities": controlled_capabilities,
            "external_research_requested": True,
            "routing_pattern": "controlled",
            "delegation_reason": (
                "The query explicitly asks for current or recent external "
                "developments; retrieve and validate external sources before "
                "synthesis without an extra specialist decision call."
            ),
        }
        logger.info(
            "Query delegation selected pattern=controlled agents=[] "
            "external_research_requested=true reason=explicit_current_research."
        )
        return decision

    if _DEFINITION_QUERY_CUES.fullmatch(normalized_query) or (
        plan.query_type == "keyword"
        and not _ANALYTICAL_CUES.search(normalized_query)
    ):
        decision = {
            "specialist_tasks": [],
            "controlled_capabilities": controlled_capabilities,
            "routing_pattern": "controlled",
            "delegation_reason": (
                "A direct definition or keyword lookup needs retrieval and "
                "answer synthesis, not specialist analysis."
            ),
        }
        logger.info(
            "Query delegation selected pattern=controlled agents=[] "
            "reason=direct_definition_or_keyword_lookup."
        )
        return decision

    wants_competitor = bool(_COMPETITOR_CUES.search(normalized_query))
    wants_trends = bool(_TRENDS_CUES.search(normalized_query))
    tasks: list[SpecialistTask] = []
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

    if len(tasks) == 2:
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
        decision = {
            "specialist_tasks": [combined_task.model_dump()],
            "controlled_capabilities": controlled_capabilities,
            "routing_pattern": "hierarchical",
            "delegation_reason": (
                "The query spans competitor and market-trend objectives; one "
                "specialist performs the integrated analysis to avoid duplicate "
                "provider calls while final synthesis retains the full evidence."
            ),
        }
    elif tasks:
        decision = {
            "specialist_tasks": [task.model_dump() for task in tasks],
            "controlled_capabilities": controlled_capabilities,
            "routing_pattern": "hierarchical",
            "delegation_reason": (
                "One relevant specialist was selected for the requested "
                "market-intelligence objective."
            ),
        }
    else:
        decision = {
            "specialist_tasks": [],
            "controlled_capabilities": controlled_capabilities,
            "routing_pattern": "controlled",
            "delegation_reason": (
                "No autonomous specialist is needed; use the existing RAG "
                "answer path and any explicitly requested capabilities."
            ),
        }
    logger.info(
        "Query delegation selected pattern=%s agents=%s capabilities=%s.",
        decision["routing_pattern"],
        [task["agent"] for task in decision["specialist_tasks"]],
        decision["controlled_capabilities"],
    )
    return decision


def _run_specialist(
    task: dict[str, Any],
    query: str,
    user_id: str,
    top_k: int,
    evidence: list[RetrievedEvidence],
    prior_findings: list[dict[str, Any]],
    initial_retrieval_methods: list[str],
    request_deadline: float | None,
    document_ids: list[str] | None = None,
) -> dict[str, Any]:
    specialist_task = SpecialistTask.model_validate(task)
    runners = {
        "competitor_intelligence": run_competitor_intelligence,
        "market_trends": run_market_trends,
    }
    return runners[specialist_task.agent](
        task=specialist_task.model_dump(),
        query=query,
        user_id=user_id,
        top_k=top_k,
        evidence=evidence,
        prior_findings=prior_findings,
        initial_retrieval_methods=initial_retrieval_methods,
        request_deadline=request_deadline,
        document_ids=document_ids,
    )


def _route_initial(state: OrchestratorState) -> str | list[Send]:
    pattern = state["routing_pattern"]
    if pattern == "parallel":
        return [
            Send(
                "specialist_runner",
                {
                    "task": task,
                    "query": state["query"],
                    "user_id": state["user_id"],
                    "top_k": state["top_k"],
                    "document_ids": state.get("document_ids", []),
                    "evidence": state["evidence"],
                    "prior_findings": [],
                    "initial_retrieval_methods": state["plan"].retrieval_methods,
                    "request_deadline": state.get("request_deadline"),
                },
            )
            for task in state["specialist_tasks"]
        ]
    if pattern == "sequential":
        return "run_sequential_competitor"
    if pattern == "hierarchical":
        return "run_single_specialist"
    return "synthesize"


def _specialist_runner(state: dict[str, Any]) -> dict[str, Any]:
    finding = _run_specialist(
        task=state["task"],
        query=state["query"],
        user_id=state["user_id"],
        top_k=state["top_k"],
        evidence=state.get("evidence", []),
        prior_findings=state.get("prior_findings", []),
        initial_retrieval_methods=state.get("initial_retrieval_methods", []),
        request_deadline=state.get("request_deadline"),
        document_ids=state.get("document_ids", []),
    )
    specialist_evidence = finding.pop("_retrieved_evidence", [])
    return {
        "agent_findings": [finding],
        "specialist_evidence": specialist_evidence,
    }


def _run_sequential_competitor(state: OrchestratorState) -> dict[str, Any]:
    task = next(
        item
        for item in state["specialist_tasks"]
        if item["agent"] == "competitor_intelligence"
    )
    finding = _run_specialist(
        task=task,
        query=state["query"],
        user_id=state["user_id"],
        top_k=state["top_k"],
        evidence=state["evidence"],
        prior_findings=[],
        initial_retrieval_methods=state["plan"].retrieval_methods,
        request_deadline=state.get("request_deadline"),
        document_ids=state.get("document_ids", []),
    )
    specialist_evidence = finding.pop("_retrieved_evidence", [])
    return {
        "agent_findings": [finding],
        "specialist_evidence": specialist_evidence,
    }


def _run_sequential_trends(state: OrchestratorState) -> dict[str, Any]:
    task = next(
        item
        for item in state["specialist_tasks"]
        if item["agent"] == "market_trends"
    )
    finding = _run_specialist(
        task=task,
        query=state["query"],
        user_id=state["user_id"],
        top_k=state["top_k"],
        evidence=_merge_specialist_evidence(
            state["evidence"],
            state.get("specialist_evidence", []),
        ),
        prior_findings=state.get("agent_findings", []),
        initial_retrieval_methods=state["plan"].retrieval_methods,
        request_deadline=state.get("request_deadline"),
        document_ids=state.get("document_ids", []),
    )
    specialist_evidence = finding.pop("_retrieved_evidence", [])
    return {
        "agent_findings": [finding],
        "specialist_evidence": specialist_evidence,
    }


def _run_single_specialist(state: OrchestratorState) -> dict[str, Any]:
    return _specialist_runner(
        {
            "task": state["specialist_tasks"][0],
            "query": state["query"],
            "user_id": state["user_id"],
            "top_k": state["top_k"],
            "document_ids": state.get("document_ids", []),
            "evidence": state["evidence"],
            "prior_findings": [],
            "initial_retrieval_methods": state["plan"].retrieval_methods,
            "request_deadline": state.get("request_deadline"),
        }
    )


def _synthesize(state: OrchestratorState) -> dict[str, Any]:
    query = state["plan"].normalized_query
    capabilities = state.get("controlled_capabilities", [])
    if capabilities:
        query += (
            "\nAddress these controlled analysis lenses only where supported "
            "by the evidence: " + ", ".join(capabilities) + "."
        )
    evidence = _merge_specialist_evidence(
        state["evidence"], state.get("specialist_evidence", [])
    )
    external_evidence: list[RetrievedEvidence] = []
    if state.get("external_research_requested"):
        normalized_query = " ".join(query.casefold().split())
        entities = sorted({
            company_name
            for item in evidence
            for company_name in [item.metadata.get("company_name")]
            if isinstance(company_name, str)
            and company_name.strip()
            and company_name.casefold() in normalized_query
        })
        entity_context = [
            item
            for item in evidence
            if entities
            and isinstance(item.metadata.get("company_name"), str)
            and item.metadata["company_name"].casefold()
            in {entity.casefold() for entity in entities}
        ][:3]
        industry_context = [
            item
            for item in evidence
            if item.metadata.get("evidence_origin") == "SQL"
            or "sql" in item.retrieval_methods
        ][:3]
        context_candidates = [
            *entity_context,
            *industry_context,
            *evidence[:3],
        ]
        internal_context = []
        seen_context_ids: set[str] = set()
        for item in context_candidates:
            if item.evidence_id in seen_context_ids:
                continue
            internal_context.append(
                {
                    "source": item.source,
                    "evidence_id": item.evidence_id,
                    "text": item.text,
                }
            )
            seen_context_ids.add(item.evidence_id)
        external_evidence, external_status = research_with_tavily(
            query=query,
            industry_query=query,
            entities=entities,
            user_query=query,
            internal_context=internal_context,
        )
        known_evidence = {evidence_registry_key(item) for item in evidence}
        for item in external_evidence:
            if evidence_registry_key(item) not in known_evidence:
                evidence.append(item)
                known_evidence.add(evidence_registry_key(item))
        requested_external_dimensions = requested_research_dimensions(query)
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
        logger.info(
            "Direct current-research retrieval completed status=%s "
            "entity_count=%d evidence_count=%d requested_dimensions=%s "
            "missing_dimensions=%s.",
            external_status,
            len(entities),
            len(external_evidence),
            ",".join(requested_external_dimensions) or "none",
            ",".join(missing_external_dimensions) or "none",
        )
        if external_status == "unavailable":
            query += (
                "\n\nSystem evidence status (not user-provided): external "
                "research was unavailable. Use the supplied internal evidence "
                "only, state that current external verification could not be "
                "completed, and do not describe this status as user-provided."
            )
        elif not external_evidence:
            query += (
                "\n\nSystem evidence status: external research completed but "
                "returned no accepted sources. State this source-coverage "
                "limitation without treating it as proof that no external "
                "information exists."
            )
        if missing_external_dimensions:
            query += (
                "\n\nSystem evidence coverage gap: targeted external research "
                "returned no accepted source for "
                + ", ".join(missing_external_dimensions)
                + ". State that gap explicitly. Do not treat internal or "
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
    graph = StateGraph(OrchestratorState)

    def retrieve_evidence(state: OrchestratorState) -> dict[str, Any]:
        with observation(
            "orchestration.retrieve_evidence",
            as_type="chain",
            input={"query": state["query"]},
            metadata={"top_k": state["top_k"]},
        ) as span:
            plan, evidence = retrieve(
                query=state["query"],
                user_id=state["user_id"],
                top_k=state["top_k"],
                document_ids=state.get("document_ids", []),
            )
            if span is not None:
                span.update(
                    output={
                        "query_type": plan.query_type,
                        "retrieval_methods": plan.retrieval_methods,
                        "evidence_count": len(evidence),
                    }
                )
            return {"plan": plan, "evidence": evidence}

    def decide(state: OrchestratorState) -> dict[str, Any]:
        with observation(
            "orchestration.retrieval_routing",
            as_type="chain",
            input={
                "query": state["query"],
                "query_type": state["plan"].query_type,
                "retrieval_methods": state["plan"].retrieval_methods,
            },
        ) as span:
            decision = _build_routing_decision(state["query"], state["plan"])
            if span is not None:
                span.update(
                    output={
                        "routing_pattern": decision["routing_pattern"],
                        "specialist_agents": [
                            task["agent"]
                            for task in decision["specialist_tasks"]
                        ],
                        "external_research_requested": decision.get(
                            "external_research_requested", False
                        ),
                    }
                )
            return decision

    graph.add_node("retrieve", retrieve_evidence)
    graph.add_node("decide", decide)
    graph.add_node("specialist_runner", _specialist_runner)
    graph.add_node("run_single_specialist", _run_single_specialist)
    graph.add_node("run_sequential_competitor", _run_sequential_competitor)
    graph.add_node("run_sequential_trends", _run_sequential_trends)
    graph.add_node("synthesize", _synthesize)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "decide")
    graph.add_conditional_edges(
        "decide",
        _route_initial,
        {
            "parallel": "specialist_runner",
            "run_single_specialist": "run_single_specialist",
            "run_sequential_competitor": "run_sequential_competitor",
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("specialist_runner", "synthesize")
    graph.add_edge("run_single_specialist", "synthesize")
    graph.add_edge("run_sequential_competitor", "run_sequential_trends")
    graph.add_edge("run_sequential_trends", "synthesize")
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
        "Query orchestration completed pattern=%s agent_count=%d.",
        state["routing_pattern"],
        len(state.get("agent_findings", [])),
    )
    return OrchestrationResult(
        plan=state["plan"],
        evidence=state["evidence"],
        generated_answer=state["generated_answer"],
        routing_pattern=state["routing_pattern"],
        delegation_reason=state["delegation_reason"],
        controlled_capabilities=state["controlled_capabilities"],
        specialist_tasks=state.get("specialist_tasks", []),
        agent_findings=state.get("agent_findings", []),
        specialist_evidence=state.get("specialist_evidence", []),
    )
