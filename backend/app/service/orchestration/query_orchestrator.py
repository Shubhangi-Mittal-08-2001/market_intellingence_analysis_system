"""Central LangGraph orchestrator for RAG and specialist collaboration."""

import logging
import re
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.schema.agent_orchestration import (
    OrchestrationResult,
    OrchestratorState,
    SpecialistTask,
)
from app.schema.retrieval import RetrievedEvidence, evidence_registry_key
from app.service.agents.competitor_intelligence_agent import (
    run_competitor_intelligence,
)
from app.service.agents.market_trends_agent import run_market_trends
from app.service.retrieval.answer_service import generate_answer
from app.service.retrieval.retrieval_service import retrieve
from app.service.orchestration.graph_diagram import save_langgraph_png

logger = logging.getLogger(__name__)

_COMPETITOR_CUES = re.compile(
    r"\b(?:competitors?|rivals?|competitive|competitor products?|"
    r"feature comparison|market positioning|competitive landscape|"
    r"product roadmaps?|go[- ]to[- ]market|gtm|customer segments?|"
    r"competitive advantages?|strengths and weaknesses|funding rounds?|"
    r"fundraises?|investments?|acquisitions?|mergers?|product launches?|"
    r"product updates?|product releases?|release notes?|feature updates?|"
    r"pricing changes?|company profiles?|company positioning|customer segments?|"
    r"customers?|products?)\b"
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
    r"industry opportunities|policy shifts?|regulations?|compliance "
    r"requirements?|regulatory changes?|policy changes?)\b"
)
_SPECIALIST_FACT_CUES = re.compile(
    r"\b(?:latest|current|currently|recent|recently|up[- ]to[- ]date|"
    r"as of today|this year|this month|announced|announcement|news|"
    r"web search|online sources|external sources|verify externally|"
    r"funding|fundraise|investments?|acquisitions?|mergers?|"
    r"product updates?|product releases?|pricing changes?|"
    r"release notes?|company profiles?|company positioning|customer segments?|"
    r"customers?|products?|regulations?|compliance requirements?)\b",
    re.I,
)
_CROSS_IMPACT_CUES = re.compile(
    r"\b(?:impact|affect|influence|shape|implications?|in light of|"
    r"based on|relate to|drive)\b"
)
_DIRECT_FACT_QUERY = re.compile(
    r"^\s*(?:what(?:'s| is| are)|who|when|where|which|"
    r"how (?:many|much|long|old)|list|show|find|tell me|give me)\b",
    re.I,
)
_ANALYTICAL_INTENT = re.compile(
    r"\b(?:analy[sz]e|compare|contrast|evaluate|assess|recommend|"
    r"forecast|predict|summari[sz]e|drivers?|trends?|impact|implications?|"
    r"strategy|strategic|risks?|opportunities|threats?|positioning|"
    r"landscape|outlook|future|differentiators?|disruptions?|"
    r"regulatory developments?|emerging technologies?)\b",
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


def _build_routing_decision(query: str) -> dict[str, Any]:
    """Select specialists and collaboration pattern for the user query."""
    normalized_query = " ".join(query.casefold().split())
    wants_competitor = bool(_COMPETITOR_CUES.search(normalized_query))
    wants_trends = bool(_TRENDS_CUES.search(normalized_query))
    if (
        _DIRECT_FACT_QUERY.search(normalized_query)
        and not _ANALYTICAL_INTENT.search(normalized_query)
        and not _SPECIALIST_FACT_CUES.search(normalized_query)
    ):
        wants_competitor = False
        wants_trends = False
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

    controlled_capabilities = [
        capability
        for capability, cue in _CONTROLLED_CAPABILITY_CUES
        if cue.search(normalized_query)
    ]
    if len(tasks) == 2 and _CROSS_IMPACT_CUES.search(normalized_query):
        decision = {
            "specialist_tasks": [task.model_dump() for task in tasks],
            "controlled_capabilities": controlled_capabilities,
            "routing_pattern": "sequential",
            "delegation_reason": (
                "The query asks for a cross-impact, so market trends receive "
                "the competitor findings as upstream context."
            ),
        }
    elif len(tasks) == 2:
        decision = {
            "specialist_tasks": [task.model_dump() for task in tasks],
            "controlled_capabilities": controlled_capabilities,
            "routing_pattern": "parallel",
            "delegation_reason": (
                "The query contains independent competitor and market-trend "
                "objectives."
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
                    "evidence": state["evidence"],
                    "prior_findings": [],
                    "initial_retrieval_methods": state["plan"].retrieval_methods,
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
            "evidence": state["evidence"],
            "prior_findings": [],
            "initial_retrieval_methods": state["plan"].retrieval_methods,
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
    agent_findings = _bind_agent_evidence_ids(
        state.get("agent_findings", []), evidence
    )
    return {
        "evidence": evidence,
        "generated_answer": generate_answer(
            query,
            evidence,
            agent_findings=agent_findings,
        )
    }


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
    seen = {
        (
            item.document_id,
            item.node_id,
            item.source,
            item.text,
            tuple(sorted(item.source_references)),
        )
        for item in evidence
    }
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
        identity = (
            restored.document_id,
            restored.node_id,
            restored.source,
            restored.text,
            tuple(sorted(restored.source_references)),
        )
        if identity not in seen:
            merged.append(restored)
            seen.add(identity)
    return merged


def _build_orchestrator_graph():
    graph = StateGraph(OrchestratorState)

    def retrieve_evidence(state: OrchestratorState) -> dict[str, Any]:
        plan, evidence = retrieve(
            query=state["query"],
            user_id=state["user_id"],
            top_k=state["top_k"],
        )
        return {"plan": plan, "evidence": evidence}

    def decide(state: OrchestratorState) -> dict[str, Any]:
        return _build_routing_decision(state["query"])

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
) -> OrchestrationResult:
    """Run RAG retrieval, selective agent collaboration, and answer synthesis."""
    logger.info("Starting query orchestration top_k=%d.", top_k)
    state = _ORCHESTRATOR_GRAPH.invoke(
        {
            "query": query,
            "user_id": user_id,
            "top_k": top_k,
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
