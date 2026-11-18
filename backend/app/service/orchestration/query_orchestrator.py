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
from app.schema.retrieval import RetrievedEvidence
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
    r"feature comparison|market positioning|competitive landscape)\b"
)
_TRENDS_CUES = re.compile(
    r"\b(?:market trends?|industry trends?|emerging|forecast|outlook|"
    r"market growth|industry growth|market shifts?|adoption trends?|"
    r"future of the market|regulatory trends?)\b"
)
_CROSS_IMPACT_CUES = re.compile(
    r"\b(?:impact|affect|influence|shape|implications?|in light of|"
    r"based on|relate to|drive)\b"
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
    tasks: list[SpecialistTask] = []
    if wants_competitor:
        tasks.append(
            SpecialistTask(
                agent="competitor_intelligence",
                objective=(
                    "Analyze competitor positioning, products, features, and "
                    "competitive evidence relevant to the user query."
                ),
            )
        )
    if wants_trends:
        tasks.append(
            SpecialistTask(
                agent="market_trends",
                objective=(
                    "Analyze market direction, industry shifts, adoption, and "
                    "trend evidence relevant to the user query."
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
                },
            )
            for task in state["specialist_tasks"]
        ]
    if pattern == "sequential":
        return "run_sequential_competitor"
    if pattern == "hierarchical":
        return "run_single_specialist"
    return "prepare_synthesis"


def _specialist_runner(state: dict[str, Any]) -> dict[str, Any]:
    finding = _run_specialist(
        task=state["task"],
        query=state["query"],
        user_id=state["user_id"],
        top_k=state["top_k"],
        evidence=state.get("evidence", []),
        prior_findings=state.get("prior_findings", []),
    )
    return {
        "task_results": [finding],
        "execution_records": [finding],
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
    )
    return {
        "task_results": [finding],
        "execution_records": [finding],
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
        evidence=state["evidence"],
        prior_findings=state.get("task_results", []),
    )
    return {
        "task_results": [finding],
        "execution_records": [finding],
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
        }
    )


def _prepare_synthesis(state: OrchestratorState) -> dict[str, Any]:
    evidence = list(state["evidence"])
    original_evidence_count = len(evidence)
    specialist_evidence_count = 0
    for finding in state.get("task_results", []):
        if not finding.get("finding") or not finding.get("source_references"):
            logger.info(
                "Specialist finding excluded from synthesis agent=%s "
                "has_finding=%s source_reference_count=%d.",
                finding.get("agent", "unknown"),
                bool(finding.get("finding")),
                len(finding.get("source_references", [])),
            )
            continue
        evidence.append(
            RetrievedEvidence(
                text=(
                    f"{finding['agent']} specialist finding "
                    f"(quality: {finding['quality_status']}): "
                    f"{finding['finding']}\nEvidence gaps: "
                    f"{'; '.join(finding['evidence_gaps']) or 'none reported'}"
                ),
                source=f"{finding['agent']} specialist analysis",
                metadata={
                    "agent": finding["agent"],
                    "quality_status": finding["quality_status"],
                    "evidence_gaps": finding["evidence_gaps"],
                },
                source_references=list(finding["source_references"]),
                retrieval_methods=[],
            )
        )
        specialist_evidence_count += 1
    logger.info(
        "Synthesis evidence prepared original_evidence_count=%d "
        "specialist_finding_count=%d total_evidence_count=%d.",
        original_evidence_count,
        specialist_evidence_count,
        len(evidence),
    )
    return {"synthesis_evidence": evidence}


def _synthesize(state: OrchestratorState) -> dict[str, Any]:
    evidence = state.get("synthesis_evidence", state["evidence"])
    query = state["plan"].normalized_query
    capabilities = state.get("controlled_capabilities", [])
    if capabilities:
        query += (
            "\nAddress these controlled analysis lenses only where supported "
            "by the evidence: " + ", ".join(capabilities) + "."
        )
    return {"generated_answer": generate_answer(query, evidence)}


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
    graph.add_node("prepare_synthesis", _prepare_synthesis)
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
            "prepare_synthesis": "prepare_synthesis",
        },
    )
    graph.add_edge("specialist_runner", "prepare_synthesis")
    graph.add_edge("run_single_specialist", "prepare_synthesis")
    graph.add_edge("run_sequential_competitor", "run_sequential_trends")
    graph.add_edge("run_sequential_trends", "prepare_synthesis")
    graph.add_edge("prepare_synthesis", "synthesize")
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
            "task_results": [],
            "execution_records": [],
        }
    )
    logger.info(
        "Query orchestration completed pattern=%s agent_count=%d.",
        state["routing_pattern"],
        len(state.get("execution_records", [])),
    )
    return OrchestrationResult(
        plan=state["plan"],
        evidence=state["evidence"],
        synthesis_evidence=state.get("synthesis_evidence", state["evidence"]),
        generated_answer=state["generated_answer"],
        routing_pattern=state["routing_pattern"],
        delegation_reason=state["delegation_reason"],
        controlled_capabilities=state["controlled_capabilities"],
        execution_records=state.get("execution_records", []),
    )
