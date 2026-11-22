"""Market Trends specialist agent entry point."""

import logging
from typing import Any

from app.schema.agent_orchestration import SpecialistTask
from app.schema.retrieval import RetrievedEvidence
from app.service.agents.specialist_workflow import (
    build_specialist_workflow,
    run_specialist_workflow,
)
from app.service.orchestration.graph_diagram import save_langgraph_png

logger = logging.getLogger(__name__)
_FOCUS = (
    "market size, CAGR and its stated period/segment, industry shifts, "
    "adoption, regulation, and evidence for or against direct growth drivers"
)
_WORKFLOW = build_specialist_workflow()
save_langgraph_png(_WORKFLOW, "market_trends_agent")


def run_market_trends(
    task: dict[str, Any],
    query: str,
    user_id: str,
    top_k: int,
    evidence: list[RetrievedEvidence],
    prior_findings: list[dict[str, Any]],
    initial_retrieval_methods: list[str] | None = None,
    request_deadline: float | None = None,
    document_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run market-trend analysis with upstream findings and shared evidence."""
    specialist_task = SpecialistTask.model_validate(task)
    if specialist_task.agent != "market_trends":
        raise ValueError("Market Trends agent received an incompatible task.")
    logger.info("Starting market trends workflow.")
    finding = run_specialist_workflow(
        _WORKFLOW,
        focus=_FOCUS,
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
    logger.info(
        "Market trends workflow completed status=%s.",
        finding["status"],
    )
    return finding
